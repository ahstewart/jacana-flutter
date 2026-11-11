import 'dart:convert';

/// Parses a labels / vocabulary file into a list indexed by class or token ID.
///
/// Accepts one entry per line, a JSON list, a JSON `{index: label}` map, a
/// Hugging Face config.json (its `id2label`), or a JSON `{token: index}` map
/// (vocab.json).
List<String> parseLabels(String content) {
  final trimmed = content.trimLeft();
  if (trimmed.startsWith('[') || trimmed.startsWith('{')) {
    final Object? decoded;
    try {
      decoded = jsonDecode(content);
    } on FormatException {
      return _lines(content);
    }
    if (decoded is List) return [for (final v in decoded) '$v'];
    if (decoded is Map) {
      // A whole Hugging Face config.json: the labels are under id2label.
      final source = decoded['id2label'] is Map ? decoded['id2label'] as Map : decoded;
      final byIndex = <int, String>{};
      for (final e in source.entries) {
        final keyIndex = int.tryParse('${e.key}');
        if (keyIndex != null) {
          byIndex[keyIndex] = '${e.value}';
        } else if (e.value is int) {
          byIndex[e.value as int] = '${e.key}';
        }
      }
      if (byIndex.isEmpty) return const [];
      final size = byIndex.keys.reduce((a, b) => a > b ? a : b) + 1;
      return [for (var i = 0; i < size; i++) byIndex[i] ?? 'class $i'];
    }
  }
  return _lines(content);
}

List<String> _lines(String content) => [
  for (final line in const LineSplitter().convert(content))
    if (line.trim().isNotEmpty) line.trim(),
];
