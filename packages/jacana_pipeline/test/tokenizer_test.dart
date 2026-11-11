import 'dart:convert';
import 'dart:io';

import 'package:jacana_pipeline/jacana_pipeline.dart';
import 'package:test/test.dart';

/// Conformance against the Hugging Face `tokenizers` library.
///
/// test/goldens/tokenizers.json holds the reference IDs; the tokenizer.json
/// files themselves are fetched by `python tool/tokenizer_goldens.py` and are
/// not committed, so a family whose file is absent is skipped.
void main() {
  final goldens = jsonDecode(File('test/goldens/tokenizers.json').readAsStringSync()) as Map<String, dynamic>;

  for (final entry in goldens.entries) {
    final file = File('test/.fixtures/tokenizers/${entry.key}/tokenizer.json');
    final cases = (entry.value['cases'] as List).cast<Map<String, dynamic>>();

    group('${entry.key} (${entry.value['repo']})', () {
      late Tokenizer tokenizer;
      setUpAll(() {
        tokenizer = Tokenizer.fromTokenizerJson(jsonDecode(file.readAsStringSync()) as Map<String, dynamic>);
      });

      for (final c in cases) {
        final text = c['text'] as String;
        test(jsonEncode(text), () {
          expect(tokenizer.tokenize(text), c['ids'], reason: 'ids');
          expect(
            tokenizer.encode(text, padding: false, truncation: false),
            c['ids_with_special'],
            reason: 'ids with special tokens',
          );
          expect(
            tokenizer.decode((c['ids_with_special'] as List).cast<int>()),
            c['decoded'],
            reason: 'decode, skipping special tokens',
          );
          expect(
            tokenizer.decode((c['ids'] as List).cast<int>(), skipSpecialTokens: false),
            c['decoded_raw'],
            reason: 'decode, keeping special tokens',
          );
        });
      }
    }, skip: file.existsSync() ? null : 'run `python tool/tokenizer_goldens.py` to fetch the fixture');
  }

  group('encode', () {
    final tokenizer = Tokenizer.fromVocabTxt(
      ['[PAD]', '[UNK]', '[CLS]', '[SEP]', 'hello', 'world', '##s', '!'].join('\n'),
    );

    test('pads on the right to max_length', () {
      expect(tokenizer.encode('hello worlds!', maxLength: 8), [2, 4, 5, 6, 7, 3, 0, 0]);
    });

    test('truncates the text and keeps the closing special token', () {
      expect(tokenizer.encode('hello world hello world', maxLength: 4), [2, 4, 5, 3]);
    });

    test('unpadded and without special tokens', () {
      expect(tokenizer.encode('hello', padding: false, addSpecialTokens: false), [4]);
    });

    test('unknown words map to [UNK]; decode skips special tokens', () {
      expect(tokenizer.tokenize('hello there'), [4, 1]);
      expect(tokenizer.decode([2, 4, 5, 6, 3, 0]), 'hello worlds');
    });

    test('a vocab.txt with capitalized tokens is treated as cased', () {
      final cased = Tokenizer.fromVocabTxt(['[PAD]', '[UNK]', '[CLS]', '[SEP]', 'Hello', 'hello'].join('\n'));
      expect(cased.tokenize('Hello hello'), [4, 5]);
      expect(tokenizer.tokenize('HELLO'), [4]);
    });
  });
}
