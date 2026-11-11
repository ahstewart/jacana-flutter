import 'dart:convert';
import 'dart:io';

import 'package:jacana_pipeline/jacana_pipeline.dart';
import 'package:path/path.dart' as p;
import 'package:yaml/yaml.dart';

/// Reads a pipeline config from JSON or YAML.
Map<String, dynamic> readConfig(String path) {
  final text = File(path).readAsStringSync();
  final Object? decoded = text.trimLeft().startsWith('{') ? jsonDecode(text) : _plain(loadYaml(text));
  if (decoded is! Map<String, dynamic>) {
    throw FormatException('$path does not contain a pipeline config mapping');
  }
  return decoded;
}

Object? _plain(Object? node) => switch (node) {
  YamlMap m => <String, dynamic>{for (final e in m.entries) '${e.key}': _plain(e.value)},
  YamlList l => [for (final v in l) _plain(v)],
  _ => node,
};

/// Locates and loads the files a pipeline needs.
///
/// [assetsDir] uses the app's download layout: flat files named `labels`,
/// `tokenizer` (tokenizer.json content) and `vocab` (vocab.txt content).
/// Explicit paths win over it.
class AssetLoader {
  final String? assetsDir;
  final String configPath;
  final List<String> notes = [];

  AssetLoader({required this.configPath, this.assetsDir});

  String? _inAssetsDir(List<String> names) {
    if (assetsDir == null) return null;
    for (final name in names) {
      final path = p.join(assetsDir!, name);
      if (File(path).existsSync()) return path;
    }
    return null;
  }

  /// A path named inside the config (labels_url, vocab_file) may be relative
  /// to the working directory, the config file, or the config's project root.
  String? _resolveReference(String? reference) {
    if (reference == null || reference.isEmpty || reference.contains('://')) return null;
    final configDir = p.dirname(p.absolute(configPath));
    for (final candidate in [
      reference,
      p.join(configDir, reference),
      p.join(p.dirname(configDir), reference),
      p.join(configDir, p.basename(reference)),
    ]) {
      if (File(candidate).existsSync()) return candidate;
    }
    return null;
  }

  List<String>? loadLabels(PipelineSpec spec, {String? explicit}) {
    String? referenced;
    for (final block in spec.postprocessing) {
      referenced ??= block.stepNamed('map_labels')?.string('labels_url');
    }
    final path = explicit ??
        _inAssetsDir(['labels', 'labels.txt']) ??
        _resolveReference(referenced);
    if (path == null) {
      if (referenced != null) notes.add("labels file '$referenced' not found");
      return null;
    }
    notes.add('labels: $path');
    return parseLabels(File(path).readAsStringSync());
  }

  List<String>? loadVocabulary(PipelineSpec spec, {String? explicit}) {
    String? referenced;
    for (final block in spec.postprocessing) {
      referenced ??= block.stepNamed('ctc_decode')?.string('vocabulary_url');
    }
    final path = explicit ?? _resolveReference(referenced);
    if (path == null) return null;
    notes.add('vocabulary: $path');
    return parseLabels(File(path).readAsStringSync());
  }

  TextTokenizer? loadTokenizer(PipelineSpec spec, {String? tokenizerJson, String? vocabTxt}) {
    final step = spec.preprocessing.map((b) => b.stepNamed('tokenize')).nonNulls.firstOrNull;
    final jsonPath = tokenizerJson ??
        _inAssetsDir(['tokenizer', 'tokenizer.json']) ??
        _resolveReference(step?.string('tokenizer_file'));
    if (jsonPath != null) {
      notes.add('tokenizer: $jsonPath');
      return Tokenizer.fromTokenizerJson(
        jsonDecode(File(jsonPath).readAsStringSync()) as Map<String, dynamic>,
      );
    }
    final vocabPath = vocabTxt ??
        _inAssetsDir(['vocab', 'vocab.txt']) ??
        _resolveReference(step?.string('vocab_file'));
    if (vocabPath != null) {
      notes.add('tokenizer (vocab.txt): $vocabPath');
      return Tokenizer.fromVocabTxt(File(vocabPath).readAsStringSync());
    }
    return null;
  }
}
