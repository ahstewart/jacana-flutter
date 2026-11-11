import 'dart:convert';

import 'package:unorm_dart/unorm_dart.dart' as unorm;

import 'errors.dart';
import 'text.dart';

/// A tokenizer built from a Hugging Face `tokenizer.json` (or a BERT
/// `vocab.txt`), following the same stages as the `tokenizers` library:
///
///   added tokens → normalizer → pre-tokenizer → model → post-processor
///
/// and the configured decoder on the way back. Supported models: BPE
/// (GPT-2, RoBERTa, Llama, Qwen, CLIP), WordPiece (BERT), Unigram
/// (SentencePiece: T5, ALBERT, XLM-R) and WordLevel.
class Tokenizer implements TextTokenizer {
  final _Normalizer _normalizer;
  final _PreTokenizer _preTokenizer;
  final _Model _model;
  final _Decoder _decoder;
  final List<_AddedToken> _addedTokens;
  final RegExp? _addedPattern;

  /// IDs wrapped around a single sequence by the post-processor.
  final List<int> _prefix;
  final List<int> _suffix;
  final Set<int> _specialIds;

  @override
  final int padId;

  @override
  final int? eosId;

  Tokenizer._(
    this._normalizer,
    this._preTokenizer,
    this._model,
    this._decoder,
    this._addedTokens,
    this._prefix,
    this._suffix, {
    required this.padId,
    required this.eosId,
  })  : _specialIds = {
          for (final t in _addedTokens)
            if (t.special) t.id,
        },
        _addedPattern = _addedTokens.isEmpty
            ? null
            : RegExp(
                // Longest first, so "<|im_start|>" wins over a shorter prefix.
                (_addedTokens.map((t) => t.content).toList()..sort((a, b) => b.length.compareTo(a.length)))
                    .map(RegExp.escape)
                    .join('|'),
              );

  int get vocabSize => _model.size;

  /// Builds a tokenizer from decoded `tokenizer.json` content.
  factory Tokenizer.fromTokenizerJson(Map<String, dynamic> json) {
    final modelJson = _map(json['model']);
    if (modelJson == null) {
      throw PipelineException('tokenize', "tokenizer.json has no 'model' section");
    }
    final model = _Model.fromJson(modelJson);
    final added = [
      for (final t in (json['added_tokens'] as List? ?? const []))
        _AddedToken(
          (t['id'] as num).toInt(),
          t['content'] as String,
          special: t['special'] == true,
        ),
    ];
    int? idOf(String token) =>
        added.where((t) => t.content == token).firstOrNull?.id ?? model.idOf(token);

    final (prefix, suffix) = _postProcessorIds(_map(json['post_processor']), idOf);
    final padding = _map(json['padding']);
    final eos = _firstId(idOf, const [
      '</s>', '<|endoftext|>', '<eos>', '<|im_end|>', '<end_of_turn>', '<|eot_id|>', '<|end|>', '[SEP]', //
    ]);
    return Tokenizer._(
      _Normalizer.fromJson(_map(json['normalizer'])),
      _PreTokenizer.fromJson(_map(json['pre_tokenizer'])),
      model,
      _Decoder.fromJson(_map(json['decoder']), model),
      added,
      prefix,
      suffix,
      // GPT-2 style tokenizers have no pad token; HF convention is to pad with EOS.
      padId: (padding?['pad_id'] as num?)?.toInt() ??
          _firstId(idOf, const ['<pad>', '[PAD]', '<|pad|>', '<|padding|>', '<|finetune_right_pad_id|>']) ??
          eos ??
          0,
      eosId: eos,
    );
  }

  /// Builds a BERT WordPiece tokenizer from `vocab.txt` (one token per line).
  ///
  /// [lowercase] defaults to what the vocabulary implies: a vocabulary with
  /// capitalized word tokens belongs to a cased model.
  factory Tokenizer.fromVocabTxt(String content, {bool? lowercase}) {
    final vocab = <String, int>{};
    for (final line in const LineSplitter().convert(content)) {
      final token = line.trim();
      if (token.isNotEmpty) vocab.putIfAbsent(token, () => vocab.length);
    }
    final cased = vocab.keys.any(
      (t) => !t.startsWith('[') && t.length > 1 && t != t.toLowerCase(),
    );
    final lower = lowercase ?? !cased;
    final model = _WordPiece(vocab, unkToken: vocab.containsKey('[UNK]') ? '[UNK]' : '<unk>');
    final added = [
      for (final name in const ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]'])
        if (vocab[name] != null) _AddedToken(vocab[name]!, name, special: true),
    ];
    final cls = vocab['[CLS]'], sep = vocab['[SEP]'];
    return Tokenizer._(
      _BertNormalizer(lowercase: lower, stripAccents: lower),
      const _BertPreTokenizer(),
      model,
      const _WordPieceDecoder('##', cleanup: true),
      added,
      [if (cls != null) cls],
      [if (sep != null) sep],
      padId: vocab['[PAD]'] ?? 0,
      eosId: sep,
    );
  }

  /// Token IDs for [text] without special tokens, truncation or padding.
  List<int> tokenize(String text) {
    final ids = <int>[];
    void encodeSection(String section, {required bool first}) {
      if (section.isEmpty) return;
      final normalized = _normalizer.normalize(section);
      for (final word in _preTokenizer.split(normalized, first: first)) {
        if (word.isNotEmpty) ids.addAll(_model.tokenize(word));
      }
    }

    // Added tokens are matched on the raw text and never split.
    final pattern = _addedPattern;
    if (pattern == null) {
      encodeSection(text, first: true);
      return ids;
    }
    final byContent = {for (final t in _addedTokens) t.content: t.id};
    var cursor = 0;
    for (final match in pattern.allMatches(text)) {
      encodeSection(text.substring(cursor, match.start), first: cursor == 0);
      ids.add(byContent[match[0]!]!);
      cursor = match.end;
    }
    encodeSection(text.substring(cursor), first: cursor == 0);
    return ids;
  }

  @override
  List<int> encode(
    String text, {
    int maxLength = 512,
    bool padding = true,
    bool truncation = true,
    bool addSpecialTokens = true,
  }) {
    var ids = tokenize(text);
    final prefix = addSpecialTokens ? _prefix : const <int>[];
    final suffix = addSpecialTokens ? _suffix : const <int>[];
    // Truncate the text, not the special tokens around it.
    final room = maxLength - prefix.length - suffix.length;
    if (truncation && ids.length > room) {
      ids = ids.sublist(0, room < 0 ? 0 : room);
    }
    final out = [...prefix, ...ids, ...suffix];
    if (padding && out.length < maxLength) {
      out.addAll(List.filled(maxLength - out.length, padId));
    }
    return out;
  }

  @override
  String decode(List<int> tokenIds, {bool skipSpecialTokens = true}) {
    final tokens = <String>[];
    for (final id in tokenIds) {
      if (skipSpecialTokens && _specialIds.contains(id)) continue;
      final token = _addedTokens.where((t) => t.id == id).firstOrNull?.content ?? _model.tokenOf(id);
      if (token != null) tokens.add(token);
    }
    return _decoder.decode(tokens);
  }
}

class _AddedToken {
  final int id;
  final String content;
  final bool special;

  const _AddedToken(this.id, this.content, {required this.special});
}

Map<String, dynamic>? _map(Object? value) => value is Map ? value.cast<String, dynamic>() : null;

int? _firstId(int? Function(String) idOf, List<String> names) {
  for (final name in names) {
    final id = idOf(name);
    if (id != null) return id;
  }
  return null;
}

/// The IDs a post-processor puts before and after a single sequence.
(List<int>, List<int>) _postProcessorIds(Map<String, dynamic>? json, int? Function(String) idOf) {
  if (json == null) return (const [], const []);
  switch (json['type']) {
    case 'TemplateProcessing':
      final special = _map(json['special_tokens']) ?? const {};
      final prefix = <int>[], suffix = <int>[];
      var seenSequence = false;
      for (final part in (json['single'] as List? ?? const [])) {
        final token = _map(_map(part)?['SpecialToken']);
        if (token == null) {
          seenSequence = true;
          continue;
        }
        final name = token['id'] as String;
        final ids = (_map(special[name])?['ids'] as List?)?.map((v) => (v as num).toInt()).toList() ??
            [if (idOf(name) != null) idOf(name)!];
        (seenSequence ? suffix : prefix).addAll(ids);
      }
      return (prefix, suffix);
    case 'BertProcessing' || 'RobertaProcessing':
      int id(String key) => ((json[key] as List)[1] as num).toInt();
      return ([id('cls')], [id('sep')]);
    case 'Sequence':
      for (final processor in (json['processors'] as List? ?? const [])) {
        final ids = _postProcessorIds(_map(processor), idOf);
        if (ids.$1.isNotEmpty || ids.$2.isNotEmpty) return ids;
      }
  }
  return (const [], const []);
}

// ------------------------------------------------------------- normalizers

abstract class _Normalizer {
  const _Normalizer();

  String normalize(String text);

  factory _Normalizer.fromJson(Map<String, dynamic>? json) {
    if (json == null) return const _Identity();
    switch (json['type']) {
      case 'Sequence':
        return _NormalizerSequence([
          for (final n in (json['normalizers'] as List? ?? const [])) _Normalizer.fromJson(_map(n)),
        ]);
      case 'BertNormalizer':
        final lowercase = json['lowercase'] as bool? ?? true;
        return _BertNormalizer(
          lowercase: lowercase,
          stripAccents: json['strip_accents'] as bool? ?? lowercase,
          cleanText: json['clean_text'] as bool? ?? true,
          handleChineseChars: json['handle_chinese_chars'] as bool? ?? true,
        );
      case 'Lowercase':
        return _Fn((t) => t.toLowerCase());
      case 'NFC':
        return _Fn(unorm.nfc);
      case 'NFD':
        return _Fn(unorm.nfd);
      case 'NFKC' || 'Precompiled':
        // SentencePiece's precompiled charsmap is NFKC plus a few whitespace rules.
        return _Fn(unorm.nfkc);
      case 'NFKD':
        return _Fn(unorm.nfkd);
      case 'StripAccents':
        return _Fn(_stripAccents);
      case 'Strip':
        final left = json['strip_left'] as bool? ?? true, right = json['strip_right'] as bool? ?? true;
        return _Fn((t) => left && right ? t.trim() : (left ? t.trimLeft() : (right ? t.trimRight() : t)));
      case 'Prepend':
        final prefix = json['prepend'] as String? ?? '';
        return _Fn((t) => t.isEmpty ? t : '$prefix$t');
      case 'Replace':
        final pattern = _pattern(json['pattern']);
        final content = json['content'] as String? ?? '';
        return _Fn((t) => t.replaceAll(pattern, content));
      default:
        throw PipelineException('tokenize', "Unsupported tokenizer normalizer '${json['type']}'");
    }
  }
}

/// A `{String: ...}` or `{Regex: ...}` pattern from tokenizer.json.
Pattern _pattern(Object? json) {
  final map = _map(json) ?? const {};
  if (map['String'] != null) return map['String'] as String;
  if (map['Regex'] != null) return RegExp(_portableRegex(map['Regex'] as String), unicode: true);
  throw PipelineException('tokenize', 'Unsupported tokenizer pattern: $json');
}

/// tokenizer.json regexes are written for Rust / Oniguruma. Dart's RegExp has
/// no inline `(?i:...)` groups, so those are expanded into character classes.
String _portableRegex(String source) {
  const marker = '(?i:';
  final out = StringBuffer();
  var i = 0;
  while (i < source.length) {
    if (!source.startsWith(marker, i)) {
      out.write(source[i++]);
      continue;
    }
    // Copy the group, replacing each literal letter with [xX].
    out.write('(?:');
    i += marker.length;
    var depth = 1;
    while (i < source.length && depth > 0) {
      final char = source[i];
      if (char == r'\' && i + 1 < source.length) {
        out..write(char)..write(source[i + 1]);
        i += 2;
        continue;
      }
      if (char == '(') depth++;
      if (char == ')') depth--;
      final lower = char.toLowerCase(), upper = char.toUpperCase();
      out.write(lower != upper ? '[$lower$upper]' : char);
      i++;
    }
  }
  return out.toString();
}

class _Identity extends _Normalizer {
  const _Identity();

  @override
  String normalize(String text) => text;
}

class _Fn extends _Normalizer {
  final String Function(String) fn;

  const _Fn(this.fn);

  @override
  String normalize(String text) => fn(text);
}

class _NormalizerSequence extends _Normalizer {
  final List<_Normalizer> steps;

  const _NormalizerSequence(this.steps);

  @override
  String normalize(String text) => steps.fold(text, (t, n) => n.normalize(t));
}

final _combiningMarks = RegExp(r'\p{Mn}', unicode: true);

String _stripAccents(String text) => unorm.nfd(text).replaceAll(_combiningMarks, '');

bool _isCjk(int cp) =>
    (cp >= 0x4E00 && cp <= 0x9FFF) ||
    (cp >= 0x3400 && cp <= 0x4DBF) ||
    (cp >= 0x20000 && cp <= 0x2A6DF) ||
    (cp >= 0x2A700 && cp <= 0x2B73F) ||
    (cp >= 0x2B740 && cp <= 0x2B81F) ||
    (cp >= 0x2B820 && cp <= 0x2CEAF) ||
    (cp >= 0xF900 && cp <= 0xFAFF) ||
    (cp >= 0x2F800 && cp <= 0x2FA1F);

final _whitespaceChar = RegExp(r'\s', unicode: true);
final _controlChar = RegExp(r'[\p{Cc}\p{Cf}\p{Cn}\p{Co}]', unicode: true);

class _BertNormalizer extends _Normalizer {
  final bool lowercase;
  final bool stripAccents;
  final bool cleanText;
  final bool handleChineseChars;

  const _BertNormalizer({
    required this.lowercase,
    required this.stripAccents,
    this.cleanText = true,
    this.handleChineseChars = true,
  });

  @override
  String normalize(String text) {
    final out = StringBuffer();
    for (final cp in text.runes) {
      final char = String.fromCharCode(cp);
      if (cleanText) {
        if (cp == 0 || cp == 0xFFFD) continue;
        if (char == '\t' || char == '\n' || char == '\r' || _whitespaceChar.hasMatch(char)) {
          out.write(' ');
          continue;
        }
        if (_controlChar.hasMatch(char)) continue;
      }
      if (handleChineseChars && _isCjk(cp)) {
        out.write(' $char ');
      } else {
        out.write(char);
      }
    }
    var result = out.toString();
    if (stripAccents) result = _stripAccents(result);
    if (lowercase) result = result.toLowerCase();
    return result;
  }
}

// ---------------------------------------------------------- pre-tokenizers

abstract class _PreTokenizer {
  const _PreTokenizer();

  /// Splits normalized [text] into the words the model tokenizes one by one.
  /// [first] is false for text that follows an added token.
  List<String> split(String text, {required bool first});

  factory _PreTokenizer.fromJson(Map<String, dynamic>? json) {
    if (json == null) return const _NoSplit();
    switch (json['type']) {
      case 'Sequence':
        return _PreTokenizerSequence([
          for (final p in (json['pretokenizers'] as List? ?? const [])) _PreTokenizer.fromJson(_map(p)),
        ]);
      case 'BertPreTokenizer':
        return const _BertPreTokenizer();
      case 'Whitespace':
        return _RegexWords(RegExp(r'\w+|[^\w\s]+', unicode: true));
      case 'WhitespaceSplit':
        return _RegexWords(RegExp(r'\S+', unicode: true));
      case 'ByteLevel':
        return _ByteLevelPre(
          addPrefixSpace: json['add_prefix_space'] as bool? ?? true,
          useRegex: json['use_regex'] as bool? ?? true,
        );
      case 'Metaspace':
        final scheme = json['prepend_scheme'] as String? ??
            ((json['add_prefix_space'] as bool? ?? true) ? 'always' : 'never');
        return _Metaspace(
          json['replacement'] as String? ?? '▁',
          prependScheme: scheme,
          splitWords: json['split'] as bool? ?? true,
        );
      case 'Punctuation':
        return _RegexWords(RegExp(r'[^\p{P}\p{S}]+|[\p{P}\p{S}]', unicode: true));
      case 'Digits':
        return _RegexWords(
          RegExp((json['individual_digits'] as bool? ?? false) ? r'\d|\D+' : r'\d+|\D+', unicode: true),
        );
      case 'Split':
        return _Split(
          _pattern(json['pattern']),
          behavior: json['behavior'] as String? ?? 'Removed',
          invert: json['invert'] as bool? ?? false,
        );
      default:
        throw PipelineException('tokenize', "Unsupported tokenizer pre-tokenizer '${json['type']}'");
    }
  }
}

class _NoSplit extends _PreTokenizer {
  const _NoSplit();

  @override
  List<String> split(String text, {required bool first}) => [text];
}

class _PreTokenizerSequence extends _PreTokenizer {
  final List<_PreTokenizer> steps;

  const _PreTokenizerSequence(this.steps);

  @override
  List<String> split(String text, {required bool first}) {
    var words = [text];
    for (final step in steps) {
      words = [
        for (final (i, word) in words.indexed) ...step.split(word, first: first && i == 0),
      ];
    }
    return words;
  }
}

class _RegexWords extends _PreTokenizer {
  final RegExp pattern;

  const _RegexWords(this.pattern);

  @override
  List<String> split(String text, {required bool first}) =>
      [for (final m in pattern.allMatches(text)) m[0]!];
}

class _Split extends _PreTokenizer {
  final Pattern pattern;
  final String behavior;
  final bool invert;

  const _Split(this.pattern, {required this.behavior, required this.invert});

  @override
  List<String> split(String text, {required bool first}) {
    final matches = pattern.allMatches(text).toList();
    if (invert) return [for (final m in matches) m[0]!];
    final out = <String>[];
    var cursor = 0;
    for (final m in matches) {
      final before = text.substring(cursor, m.start);
      final matched = m[0]!;
      switch (behavior) {
        case 'Isolated':
          out..add(before)..add(matched);
        case 'MergedWithPrevious':
          out.add(before + matched);
        case 'MergedWithNext':
          out.add(before);
          cursor = m.start;
          continue;
        default: // Removed
          out.add(before);
      }
      cursor = m.end;
    }
    out.add(text.substring(cursor));
    return out.where((w) => w.isNotEmpty).toList();
  }
}

final _punctuation = RegExp(r'[\p{P}]', unicode: true);

bool _isBertPunctuation(int cp) =>
    (cp >= 33 && cp <= 47) ||
    (cp >= 58 && cp <= 64) ||
    (cp >= 91 && cp <= 96) ||
    (cp >= 123 && cp <= 126) ||
    _punctuation.hasMatch(String.fromCharCode(cp));

/// Splits on whitespace and isolates every punctuation character.
class _BertPreTokenizer extends _PreTokenizer {
  const _BertPreTokenizer();

  @override
  List<String> split(String text, {required bool first}) {
    final words = <String>[];
    final current = StringBuffer();
    void flush() {
      if (current.isNotEmpty) {
        words.add(current.toString());
        current.clear();
      }
    }

    for (final cp in text.runes) {
      final char = String.fromCharCode(cp);
      if (_whitespaceChar.hasMatch(char)) {
        flush();
      } else if (_isBertPunctuation(cp)) {
        flush();
        words.add(char);
      } else {
        current.write(char);
      }
    }
    flush();
    return words;
  }
}

/// GPT-2's byte ↔ printable-character table.
final List<String> _byteToChar = () {
  final table = List<String>.filled(256, '');
  var next = 0;
  for (var b = 0; b < 256; b++) {
    final printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    table[b] = String.fromCharCode(printable ? b : 256 + next++);
  }
  return table;
}();

final Map<String, int> _charToByte = {for (var b = 0; b < 256; b++) _byteToChar[b]: b};

final _gpt2Words = RegExp(
  r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
  unicode: true,
);

class _ByteLevelPre extends _PreTokenizer {
  final bool addPrefixSpace;
  final bool useRegex;

  const _ByteLevelPre({required this.addPrefixSpace, required this.useRegex});

  @override
  List<String> split(String text, {required bool first}) {
    if (addPrefixSpace && text.isNotEmpty && !text.startsWith(' ')) text = ' $text';
    final pieces = useRegex ? [for (final m in _gpt2Words.allMatches(text)) m[0]!] : [text];
    return [
      for (final piece in pieces) utf8.encode(piece).map((b) => _byteToChar[b]).join(),
    ];
  }
}

/// SentencePiece-style: spaces become ▁ and words keep their leading ▁.
class _Metaspace extends _PreTokenizer {
  final String replacement;
  final String prependScheme;
  final bool splitWords;

  const _Metaspace(this.replacement, {required this.prependScheme, required this.splitWords});

  @override
  List<String> split(String text, {required bool first}) {
    var replaced = text.replaceAll(' ', replacement);
    final prepend = prependScheme == 'always' || (prependScheme == 'first' && first);
    if (prepend && replaced.isNotEmpty && !replaced.startsWith(replacement)) {
      replaced = '$replacement$replaced';
    }
    if (!splitWords) return [replaced];
    final words = <String>[];
    var start = 0;
    for (var i = replacement.length; i <= replaced.length - replacement.length; i++) {
      if (replaced.startsWith(replacement, i)) {
        words.add(replaced.substring(start, i));
        start = i;
      }
    }
    words.add(replaced.substring(start));
    return words.where((w) => w.isNotEmpty).toList();
  }
}

// ------------------------------------------------------------------ models

abstract class _Model {
  int get size;

  int? idOf(String token);

  String? tokenOf(int id);

  /// Token IDs for one pre-tokenized word.
  List<int> tokenize(String word);

  factory _Model.fromJson(Map<String, dynamic> json) {
    // Older files omit `type`; the shape of the vocabulary identifies them.
    final type = json['type'] as String? ??
        (json['merges'] != null ? 'BPE' : (json['vocab'] is List ? 'Unigram' : 'WordPiece'));
    switch (type) {
      case 'BPE':
        return _Bpe(
          _vocab(json['vocab']),
          json['merges'] as List? ?? const [],
          unkToken: json['unk_token'] as String?,
          continuingSubwordPrefix: json['continuing_subword_prefix'] as String? ?? '',
          endOfWordSuffix: json['end_of_word_suffix'] as String? ?? '',
          byteFallback: json['byte_fallback'] as bool? ?? false,
          ignoreMerges: json['ignore_merges'] as bool? ?? false,
        );
      case 'WordPiece':
        return _WordPiece(
          _vocab(json['vocab']),
          unkToken: json['unk_token'] as String? ?? '[UNK]',
          prefix: json['continuing_subword_prefix'] as String? ?? '##',
          maxInputChars: (json['max_input_chars_per_word'] as num?)?.toInt() ?? 100,
        );
      case 'Unigram':
        return _Unigram(
          json['vocab'] as List,
          unkId: (json['unk_id'] as num?)?.toInt(),
          byteFallback: json['byte_fallback'] as bool? ?? false,
        );
      case 'WordLevel':
        return _WordLevel(_vocab(json['vocab']), unkToken: json['unk_token'] as String? ?? '<unk>');
      default:
        throw PipelineException('tokenize', "Unsupported tokenizer model '$type'");
    }
  }
}

Map<String, int> _vocab(Object? json) =>
    {for (final e in (json as Map? ?? const {}).entries) e.key as String: (e.value as num).toInt()};

abstract class _VocabModel implements _Model {
  final Map<String, int> vocab;
  late final Map<int, String> _tokens = {for (final e in vocab.entries) e.value: e.key};

  _VocabModel(this.vocab);

  @override
  int get size => vocab.length;

  @override
  int? idOf(String token) => vocab[token];

  @override
  String? tokenOf(int id) => _tokens[id];

  /// `<0xE2>`-style byte tokens for text the vocabulary cannot represent.
  List<int>? byteTokens(String text) {
    final ids = <int>[];
    for (final b in utf8.encode(text)) {
      final id = vocab['<0x${b.toRadixString(16).toUpperCase().padLeft(2, '0')}>'];
      if (id == null) return null;
      ids.add(id);
    }
    return ids;
  }
}

class _Bpe extends _VocabModel {
  final Map<String, int> _ranks = {};
  final String? unkToken;
  final String continuingSubwordPrefix;
  final String endOfWordSuffix;
  final bool byteFallback;
  final bool ignoreMerges;
  final Map<String, List<int>> _cache = {};

  _Bpe(
    super.vocab,
    List merges, {
    required this.unkToken,
    required this.continuingSubwordPrefix,
    required this.endOfWordSuffix,
    required this.byteFallback,
    required this.ignoreMerges,
  }) {
    for (final (rank, merge) in merges.indexed) {
      // "a b" in older files, ["a", "b"] in newer ones.
      final String left, right;
      if (merge is List) {
        left = merge[0] as String;
        right = merge[1] as String;
      } else {
        final text = merge as String;
        final space = text.indexOf(' ');
        left = text.substring(0, space);
        right = text.substring(space + 1);
      }
      _ranks['$left\u0000$right'] = rank;
    }
  }

  @override
  List<int> tokenize(String word) {
    final cached = _cache[word];
    if (cached != null) return cached;
    final ids = _tokenize(word);
    if (_cache.length < 20000) _cache[word] = ids;
    return ids;
  }

  List<int> _tokenize(String word) {
    if (ignoreMerges && vocab.containsKey(word)) return [vocab[word]!];
    final runes = word.runes.toList();
    var symbols = [
      for (final (i, cp) in runes.indexed)
        '${i > 0 ? continuingSubwordPrefix : ''}${String.fromCharCode(cp)}'
            '${i == runes.length - 1 ? endOfWordSuffix : ''}',
    ];

    // Repeatedly merge the adjacent pair with the best (lowest) rank.
    while (symbols.length > 1) {
      var best = -1, bestRank = 1 << 62;
      for (var i = 0; i < symbols.length - 1; i++) {
        final rank = _ranks['${symbols[i]}\u0000${symbols[i + 1]}'];
        if (rank != null && rank < bestRank) {
          bestRank = rank;
          best = i;
        }
      }
      if (best < 0) break;
      final left = symbols[best], right = symbols[best + 1];
      final merged = <String>[];
      for (var i = 0; i < symbols.length; i++) {
        if (i < symbols.length - 1 && symbols[i] == left && symbols[i + 1] == right) {
          merged.add(left + right.substring(continuingSubwordPrefix.length));
          i++;
        } else {
          merged.add(symbols[i]);
        }
      }
      symbols = merged;
    }

    final ids = <int>[];
    for (final symbol in symbols) {
      final id = vocab[symbol];
      if (id != null) {
        ids.add(id);
        continue;
      }
      final bytes = byteFallback ? byteTokens(symbol) : null;
      if (bytes != null) {
        ids.addAll(bytes);
      } else if (unkToken != null && vocab[unkToken] != null) {
        ids.add(vocab[unkToken]!);
      }
    }
    return ids;
  }
}

class _WordPiece extends _VocabModel {
  final String unkToken;
  final String prefix;
  final int maxInputChars;

  _WordPiece(super.vocab, {required this.unkToken, this.prefix = '##', this.maxInputChars = 100});

  @override
  List<int> tokenize(String word) {
    final unk = [if (vocab[unkToken] != null) vocab[unkToken]!];
    final runes = word.runes.toList();
    if (runes.length > maxInputChars) return unk;
    final ids = <int>[];
    var start = 0;
    while (start < runes.length) {
      // Longest piece of the remaining word that is in the vocabulary.
      var end = runes.length;
      int? id;
      while (end > start) {
        final piece = '${start > 0 ? prefix : ''}${String.fromCharCodes(runes, start, end)}';
        id = vocab[piece];
        if (id != null) break;
        end--;
      }
      if (id == null) return unk;
      ids.add(id);
      start = end;
    }
    return ids;
  }
}

class _WordLevel extends _VocabModel {
  final String unkToken;

  _WordLevel(super.vocab, {required this.unkToken});

  @override
  List<int> tokenize(String word) =>
      [if ((vocab[word] ?? vocab[unkToken]) != null) (vocab[word] ?? vocab[unkToken])!];
}

class _Unigram implements _Model {
  final List<String> _pieces = [];
  final Map<String, int> _ids = {};
  final List<double> _scores = [];
  final int? unkId;
  final bool byteFallback;
  late final double _unkScore;
  late final int _maxPieceRunes;

  _Unigram(List vocab, {required this.unkId, required this.byteFallback}) {
    var minScore = double.infinity, longest = 1;
    for (final entry in vocab) {
      final piece = (entry as List)[0] as String;
      final score = (entry[1] as num).toDouble();
      _ids.putIfAbsent(piece, () => _pieces.length);
      _pieces.add(piece);
      _scores.add(score);
      if (score < minScore) minScore = score;
      if (piece.runes.length > longest) longest = piece.runes.length;
    }
    // SentencePiece's penalty for a character with no piece.
    _unkScore = minScore - 10;
    _maxPieceRunes = longest;
  }

  @override
  int get size => _pieces.length;

  @override
  int? idOf(String token) => _ids[token];

  @override
  String? tokenOf(int id) => id >= 0 && id < _pieces.length ? _pieces[id] : null;

  /// Viterbi search for the highest-scoring segmentation of [word].
  @override
  List<int> tokenize(String word) {
    final runes = word.runes.toList();
    final n = runes.length;
    final best = List<double>.filled(n + 1, double.negativeInfinity);
    final backStart = List<int>.filled(n + 1, 0);
    final backId = List<int?>.filled(n + 1, null);
    best[0] = 0;
    for (var end = 1; end <= n; end++) {
      for (var start = end - 1; start >= 0 && end - start <= _maxPieceRunes; start--) {
        if (best[start] == double.negativeInfinity) continue;
        final id = _ids[String.fromCharCodes(runes, start, end)];
        if (id == null) continue;
        final score = best[start] + _scores[id];
        if (score > best[end]) {
          best[end] = score;
          backStart[end] = start;
          backId[end] = id;
        }
      }
      // No piece ends here: the character is unknown.
      if (best[end - 1] != double.negativeInfinity && best[end - 1] + _unkScore > best[end]) {
        best[end] = best[end - 1] + _unkScore;
        backStart[end] = end - 1;
        backId[end] = null;
      }
    }

    final reversed = <List<int>>[];
    var end = n;
    while (end > 0) {
      final start = backStart[end];
      final id = backId[end];
      if (id != null) {
        reversed.add([id]);
      } else {
        final bytes = byteFallback ? _byteTokens(String.fromCharCodes(runes, start, end)) : null;
        reversed.add(bytes ?? [if (unkId != null) unkId!]);
      }
      end = start;
    }
    final ids = [for (final group in reversed.reversed) ...group];
    // Adjacent unknown characters collapse into one <unk>.
    return [
      for (final (i, id) in ids.indexed)
        if (!(id == unkId && i > 0 && ids[i - 1] == unkId)) id,
    ];
  }

  List<int>? _byteTokens(String text) {
    final ids = <int>[];
    for (final b in utf8.encode(text)) {
      final id = _ids['<0x${b.toRadixString(16).toUpperCase().padLeft(2, '0')}>'];
      if (id == null) return null;
      ids.add(id);
    }
    return ids;
  }
}

// ---------------------------------------------------------------- decoders

abstract class _Decoder {
  const _Decoder();

  String decode(List<String> tokens);

  factory _Decoder.fromJson(Map<String, dynamic>? json, _Model model) {
    if (json == null) {
      return model is _WordPiece ? const _WordPieceDecoder('##', cleanup: true) : const _JoinDecoder(' ');
    }
    switch (json['type']) {
      case 'ByteLevel':
        return const _ByteLevelDecoder();
      case 'WordPiece':
        return _WordPieceDecoder(json['prefix'] as String? ?? '##', cleanup: json['cleanup'] as bool? ?? true);
      case 'Metaspace':
        final scheme = json['prepend_scheme'] as String? ??
            ((json['add_prefix_space'] as bool? ?? true) ? 'always' : 'never');
        return _MetaspaceDecoder(json['replacement'] as String? ?? '▁', stripLeading: scheme != 'never');
      case 'BPEDecoder':
        return _SuffixDecoder(json['suffix'] as String? ?? '</w>');
      case 'Sequence':
        return _DecoderSequence([for (final d in (json['decoders'] as List? ?? const [])) _map(d)!]);
      case 'Fuse':
        return const _JoinDecoder('');
      default:
        // Replace / Strip / ByteFallback / CTC only make sense inside a Sequence.
        return _DecoderSequence([json]);
    }
  }
}

class _JoinDecoder extends _Decoder {
  final String separator;

  const _JoinDecoder(this.separator);

  @override
  String decode(List<String> tokens) => tokens.join(separator);
}

class _ByteLevelDecoder extends _Decoder {
  const _ByteLevelDecoder();

  @override
  String decode(List<String> tokens) {
    final bytes = <int>[];
    for (final token in tokens) {
      for (final cp in token.runes) {
        final char = String.fromCharCode(cp);
        final byte = _charToByte[char];
        // Added tokens are plain text, not byte-encoded.
        byte != null ? bytes.add(byte) : bytes.addAll(utf8.encode(char));
      }
    }
    return utf8.decode(bytes, allowMalformed: true);
  }
}

String _cleanup(String text) => text
    .replaceAll(' .', '.')
    .replaceAll(' ?', '?')
    .replaceAll(' !', '!')
    .replaceAll(' ,', ',')
    .replaceAll(" ' ", "'")
    .replaceAll(" n't", "n't")
    .replaceAll(" 'm", "'m")
    .replaceAll(' do not', " don't")
    .replaceAll(" 's", "'s")
    .replaceAll(" 've", "'ve")
    .replaceAll(" 're", "'re");

class _WordPieceDecoder extends _Decoder {
  final String prefix;
  final bool cleanup;

  const _WordPieceDecoder(this.prefix, {required this.cleanup});

  @override
  String decode(List<String> tokens) {
    // As in the reference implementation, cleanup is applied to each token
    // (with its leading space), not to the joined text.
    final out = StringBuffer();
    for (final (i, token) in tokens.indexed) {
      final piece = i == 0
          ? token
          : (token.startsWith(prefix) ? token.substring(prefix.length) : ' $token');
      out.write(cleanup ? _cleanup(piece) : piece);
    }
    return out.toString();
  }
}

class _MetaspaceDecoder extends _Decoder {
  final String replacement;
  final bool stripLeading;

  const _MetaspaceDecoder(this.replacement, {required this.stripLeading});

  @override
  String decode(List<String> tokens) {
    final text = tokens.join().replaceAll(replacement, ' ');
    return stripLeading && text.startsWith(' ') ? text.substring(1) : text;
  }
}

class _SuffixDecoder extends _Decoder {
  final String suffix;

  const _SuffixDecoder(this.suffix);

  @override
  String decode(List<String> tokens) => tokens.join().replaceAll(suffix, ' ').trimRight();
}

/// A chain of token-list transforms (the Llama / Gemma decoder shape:
/// Replace ▁ → space, ByteFallback, Fuse, Strip).
class _DecoderSequence extends _Decoder {
  final List<Map<String, dynamic>> steps;

  const _DecoderSequence(this.steps);

  static final _byteToken = RegExp(r'^<0x([0-9A-Fa-f]{2})>$');

  @override
  String decode(List<String> tokens) {
    var current = tokens;
    for (final step in steps) {
      switch (step['type']) {
        case 'Replace':
          final pattern = _pattern(step['pattern']);
          final content = step['content'] as String? ?? '';
          current = [for (final t in current) t.replaceAll(pattern, content)];
        case 'ByteFallback':
          final out = <String>[];
          final pending = <int>[];
          void flush() {
            if (pending.isEmpty) return;
            out.add(utf8.decode(pending, allowMalformed: true));
            pending.clear();
          }
          for (final token in current) {
            final match = _byteToken.firstMatch(token);
            if (match != null) {
              pending.add(int.parse(match[1]!, radix: 16));
            } else {
              flush();
              out.add(token);
            }
          }
          flush();
          current = out;
        case 'Fuse':
          current = [current.join()];
        case 'Strip':
          final content = step['content'] as String? ?? ' ';
          final start = (step['start'] as num?)?.toInt() ?? 0;
          final stop = (step['stop'] as num?)?.toInt() ?? 0;
          current = [
            for (final token in current) _strip(token, content, start, stop),
          ];
        case 'ByteLevel':
          current = [const _ByteLevelDecoder().decode(current)];
        case 'Metaspace':
          current = [_Decoder.fromJson(step, _WordLevel(const {}, unkToken: '')).decode(current)];
        case 'WordPiece':
          current = [_Decoder.fromJson(step, _WordLevel(const {}, unkToken: '')).decode(current)];
        case 'CTC':
          final pad = step['pad_token'] as String? ?? '<pad>';
          final delimiter = step['word_delimiter_token'] as String? ?? '|';
          final out = <String>[];
          String? previous;
          for (final token in current) {
            if (token != previous && token != pad) out.add(token == delimiter ? ' ' : token);
            previous = token;
          }
          current = out;
        default:
          throw PipelineException('decode_tokens', "Unsupported tokenizer decoder '${step['type']}'");
      }
    }
    return current.join();
  }

  static String _strip(String token, String content, int start, int stop) {
    var from = 0, to = token.length;
    for (var i = 0; i < start && token.startsWith(content, from); i++) {
      from += content.length;
    }
    for (var i = 0; i < stop && to - content.length >= from && token.startsWith(content, to - content.length); i++) {
      to -= content.length;
    }
    return token.substring(from, to);
  }
}
