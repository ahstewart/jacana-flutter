import 'dart:math' as math;
import 'dart:typed_data';

import 'classification.dart';
import 'errors.dart';
import 'tensor.dart';

/// A detection with its box normalized to [0, 1] as (ymin, xmin, ymax, xmax).
class Detection {
  final int index;
  final int classIndex;
  final String label;
  final double score;
  final double ymin, xmin, ymax, xmax;

  const Detection({
    required this.index,
    required this.classIndex,
    required this.label,
    required this.score,
    required this.ymin,
    required this.xmin,
    required this.ymax,
    required this.xmax,
  });

  double get area => math.max(0, ymax - ymin) * math.max(0, xmax - xmin);

  /// Map shape consumed by the app's DetectionBoxPainter.
  Map<String, dynamic> toMap() => {
    'original_index': index,
    'class_index': classIndex,
    'label': label,
    'score': score,
    'confidence': score,
    'raw_box': [ymin, xmin, ymax, xmax],
  };

  @override
  String toString() =>
      'Detection($label ${score.toStringAsFixed(3)} '
      '[$ymin, $xmin, $ymax, $xmax])';
}

double iou(Detection a, Detection b) {
  final interH = math.min(a.ymax, b.ymax) - math.max(a.ymin, b.ymin);
  final interW = math.min(a.xmax, b.xmax) - math.max(a.xmin, b.xmin);
  if (interH <= 0 || interW <= 0) return 0;
  final inter = interH * interW;
  return inter / (a.area + b.area - inter);
}

/// Decodes raw detection tensors into thresholded [Detection]s, best first.
///
/// * [boxes]: N×4 values in [coordinateFormat].
/// * [scores]: either N values (one score per box, with [classes] giving the
///   class of each box) or N×[numClasses] per-class scores (argmax is taken).
/// * [count]: number of valid rows (from a num_detections tensor); all N rows
///   are used when null.
/// * Pixel coordinate formats need [inputWidth] and [inputHeight].
List<Detection> decodeDetections({
  required Float32List boxes,
  required Float32List scores,
  Float32List? classes,
  int? numClasses,
  int? count,
  double threshold = 0.5,
  String coordinateFormat = 'normalized_ymin_xmin_ymax_xmax',
  List<String>? labels,
  int? labelOffset,
  int? inputWidth,
  int? inputHeight,
}) {
  if (boxes.length % 4 != 0) {
    throw PipelineException('decode_boxes', 'Box tensor size ${boxes.length} is not a multiple of 4');
  }
  final n = boxes.length ~/ 4;
  final perClass = numClasses != null && numClasses > 1 && scores.length == n * numClasses;
  if (!perClass && scores.length != n) {
    throw PipelineException(
      'filter_by_score',
      'Score tensor has ${scores.length} values for $n boxes',
    );
  }
  if (classes != null && classes.length != n) {
    throw PipelineException('map_labels', 'Class tensor has ${classes.length} values for $n boxes');
  }
  final rows = math.min(n, count ?? n);
  final offset = resolveLabelOffset(
    numClasses ?? (labels?.length ?? 0),
    labels?.length ?? 0,
    labelOffset: labelOffset,
  );
  final decode = _boxDecoder(coordinateFormat, inputWidth, inputHeight);

  final out = <Detection>[];
  for (var i = 0; i < rows; i++) {
    double score;
    int cls;
    if (perClass) {
      cls = 0;
      score = scores[i * numClasses];
      for (var c = 1; c < numClasses; c++) {
        final s = scores[i * numClasses + c];
        if (s > score) {
          score = s;
          cls = c;
        }
      }
    } else {
      score = scores[i];
      cls = classes != null ? classes[i].round() : 0;
    }
    if (score < threshold) continue;
    final b = decode(boxes[i * 4], boxes[i * 4 + 1], boxes[i * 4 + 2], boxes[i * 4 + 3]);
    out.add(Detection(
      index: i,
      classIndex: cls,
      label: labelFor(cls, labels, offset),
      score: score,
      ymin: b[0].clamp(0.0, 1.0),
      xmin: b[1].clamp(0.0, 1.0),
      ymax: b[2].clamp(0.0, 1.0),
      xmax: b[3].clamp(0.0, 1.0),
    ));
  }
  out.sort((a, b) => b.score.compareTo(a.score));
  return out;
}

/// Greedy non-maximum suppression. Class-aware by default: boxes of different
/// classes never suppress each other.
List<Detection> nonMaxSuppression(
  List<Detection> detections, {
  double iouThreshold = 0.5,
  bool classAware = true,
  int? maxDetections,
}) {
  final sorted = [...detections]..sort((a, b) => b.score.compareTo(a.score));
  final kept = <Detection>[];
  for (final d in sorted) {
    final suppressed = kept.any(
      (k) => (!classAware || k.classIndex == d.classIndex) && iou(k, d) > iouThreshold,
    );
    if (!suppressed) kept.add(d);
    if (maxDetections != null && kept.length >= maxDetections) break;
  }
  return kept;
}

typedef _Decoder = List<double> Function(double a, double b, double c, double d);

_Decoder _boxDecoder(String format, int? inputWidth, int? inputHeight) {
  final f = format.toLowerCase();
  final pixel = f.startsWith('pixel');
  if (pixel && (inputWidth == null || inputHeight == null)) {
    throw PipelineException('decode_boxes', 'Pixel box format "$format" needs the input width/height');
  }
  final sx = pixel ? 1 / inputWidth! : 1.0;
  final sy = pixel ? 1 / inputHeight! : 1.0;
  final layout = f.replaceFirst(RegExp(r'^(normalized|pixel)_'), '');
  return switch (layout) {
    'ymin_xmin_ymax_xmax' => (a, b, c, d) => [a * sy, b * sx, c * sy, d * sx],
    'xmin_ymin_xmax_ymax' => (a, b, c, d) => [b * sy, a * sx, d * sy, c * sx],
    'cx_cy_w_h' => (a, b, c, d) => [
      (b - d / 2) * sy,
      (a - c / 2) * sx,
      (b + d / 2) * sy,
      (a + c / 2) * sx,
    ],
    _ => throw PipelineException('decode_boxes', 'Unknown coordinate format: $format'),
  };
}

/// The values of a two-axis tensor (ignoring axes of size 1) as rows of
/// [rowWidth], transposing when the rows lie along the first axis — e.g.
/// boxes exported as [1, 4, N] instead of [1, N, 4].
Float32List rowMajor(Tensor tensor, {required int rowWidth}) {
  final values = tensor.toFloat32();
  final dims = tensor.shape.where((d) => d != 1).toList();
  if (dims.length != 2 || dims[1] == rowWidth || dims[0] != rowWidth) return values;
  final n = dims[1];
  final out = Float32List(values.length);
  for (var row = 0; row < n; row++) {
    for (var column = 0; column < rowWidth; column++) {
      out[row * rowWidth + column] = values[column * n + row];
    }
  }
  return out;
}

/// The pieces of a fused detection tensor; see [splitFusedDetections].
typedef FusedDetections = ({Float32List boxes, Float32List scores, Float32List? classes, int? numClasses});

/// Splits a YOLO-style output, where each row holds a box together with its
/// scores, into the separate tensors [decodeDetections] takes.
///
/// [layout] says what a row holds after its 4 box values:
///   * `boxes_scores`: one score per class;
///   * `boxes_objectness_scores`: an objectness score, then one score per
///     class (the final score is their product);
///   * `boxes_score_class`: one score and a class index.
///
/// Rows may run along the last axis ([1, N, 4+C]) or the middle one
/// ([1, 4+C, N], as Ultralytics exports them).
FusedDetections splitFusedDetections(Tensor tensor, String layout) {
  final dims = tensor.shape.where((d) => d != 1).toList();
  if (dims.length == 1) dims.insert(0, 1);
  if (dims.length != 2) {
    throw PipelineException('decode_boxes', "Cannot split a tensor of shape ${tensor.shape} with layout '$layout'");
  }
  final lead = layout == 'boxes_objectness_scores' ? 5 : 4;
  // An axis can be the row only if it is long enough to hold the layout. When
  // both are, the row is the shorter one: far fewer values per box than boxes.
  bool canBeRow(int size) => layout == 'boxes_score_class' ? size == 6 : size > lead;
  final lastIsRow = canBeRow(dims[1]) && (!canBeRow(dims[0]) || dims[1] <= dims[0]);
  if (!lastIsRow && !canBeRow(dims[0])) {
    throw PipelineException(
      'decode_boxes',
      "Tensor of shape ${tensor.shape} does not fit layout '$layout'",
    );
  }
  final rowsFirst = lastIsRow;
  final n = rowsFirst ? dims[0] : dims[1];
  final width = rowsFirst ? dims[1] : dims[0];
  final values = tensor.toFloat32();
  double at(int row, int column) => values[rowsFirst ? row * width + column : column * n + row];

  final boxes = Float32List(n * 4);
  for (var i = 0; i < n; i++) {
    for (var c = 0; c < 4; c++) {
      boxes[i * 4 + c] = at(i, c);
    }
  }
  if (layout == 'boxes_score_class') {
    return (
      boxes: boxes,
      scores: Float32List.fromList([for (var i = 0; i < n; i++) at(i, 4)]),
      classes: Float32List.fromList([for (var i = 0; i < n; i++) at(i, 5)]),
      numClasses: null,
    );
  }
  final numClasses = width - lead;
  final scores = Float32List(n * numClasses);
  for (var i = 0; i < n; i++) {
    final objectness = lead == 5 ? at(i, 4) : 1.0;
    for (var c = 0; c < numClasses; c++) {
      scores[i * numClasses + c] = at(i, lead + c) * objectness;
    }
  }
  return (boxes: boxes, scores: scores, classes: null, numClasses: numClasses);
}

/// 'pixel' or 'normalized' when the box values make it unambiguous, else null.
///
/// Normalized coordinates stay near [0, 1]; pixel coordinates of any box that
/// is not in the top-left corner are far larger.
String? detectCoordinateSpace(Float32List boxes) {
  var maxValue = 0.0;
  for (final v in boxes) {
    if (v.isFinite && v > maxValue) maxValue = v;
  }
  if (maxValue > 4.0) return 'pixel';
  if (maxValue > 0 && maxValue <= 1.5) return 'normalized';
  return null;
}
