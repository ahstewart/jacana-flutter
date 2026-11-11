import 'dart:typed_data';

class Classification {
  final int index;
  final String label;
  final double score;

  const Classification(this.index, this.label, this.score);

  Map<String, dynamic> toMap() => {
    'index': index,
    'label': label,
    'confidence': score,
  };

  @override
  String toString() => 'Classification($index, $label, $score)';
}

/// Resolves how class indices map onto [labels].
///
/// [labelOffset] is the number of leading model classes that have no entry in
/// the label file: class i uses labels[i - labelOffset]. When not given, a
/// label file exactly one shorter than the class count is assumed to omit a
/// leading background class (the common 1001-vs-1000 ImageNet case).
int resolveLabelOffset(int numClasses, int numLabels, {int? labelOffset}) {
  if (labelOffset != null) return labelOffset;
  return numLabels == numClasses - 1 ? 1 : 0;
}

/// Label for [classIndex], or a placeholder when the label file has no entry.
String labelFor(int classIndex, List<String>? labels, int labelOffset) {
  final i = classIndex - labelOffset;
  if (labels != null && i >= 0 && i < labels.length) return labels[i];
  return 'class $classIndex';
}

/// The [k] highest-scoring classes, best first. Never throws on a label/class
/// count mismatch; unlabelled classes get a placeholder name.
List<Classification> topK(
  Float32List scores, {
  List<String>? labels,
  int? labelOffset,
  int k = 5,
}) {
  final offset = resolveLabelOffset(
    scores.length,
    labels?.length ?? 0,
    labelOffset: labelOffset,
  );
  final indices = List<int>.generate(scores.length, (i) => i)
    ..sort((a, b) => scores[b].compareTo(scores[a]));
  return [
    for (final i in indices.take(k < 0 ? scores.length : k))
      Classification(i, labelFor(i, labels, offset), scores[i]),
  ];
}
