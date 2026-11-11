import 'dart:typed_data';

import 'errors.dart';

/// Index of the largest value in each consecutive row of [width] values.
Int32List argmaxRows(Float32List values, int width) {
  if (width <= 0 || values.length % width != 0) {
    throw ArgumentError('Cannot split ${values.length} values into rows of $width');
  }
  final rows = values.length ~/ width;
  final out = Int32List(rows);
  for (var r = 0; r < rows; r++) {
    var best = 0;
    var bestV = values[r * width];
    for (var c = 1; c < width; c++) {
      final v = values[r * width + c];
      if (v > bestV) {
        bestV = v;
        best = c;
      }
    }
    out[r] = best;
  }
  return out;
}

/// Greedy CTC decoding of [logits] laid out as T×[vocabSize].
///
/// Takes the argmax per timestep, collapses repeats, drops [blankId], and maps
/// IDs through [vocabulary]; [wordDelimiter] tokens become spaces.
String ctcGreedyDecode(
  Float32List logits,
  int vocabSize, {
  required List<String> vocabulary,
  int blankId = 0,
  String wordDelimiter = '|',
}) {
  if (vocabulary.isEmpty) {
    throw PipelineException('ctc_decode', 'No vocabulary loaded for CTC decoding');
  }
  final ids = argmaxRows(logits, vocabSize);
  final sb = StringBuffer();
  int? prev;
  for (final id in ids) {
    if (id != prev && id != blankId && id < vocabulary.length) {
      final token = vocabulary[id];
      sb.write(token == wordDelimiter ? ' ' : token);
    }
    prev = id;
  }
  return sb.toString().replaceAll(RegExp(r'\s+'), ' ').trim();
}

/// Per-pixel class indices from a segmentation output.
///
/// Accepts [1, H, W, C] / [H, W, C] class scores (argmax over C), or
/// [1, H, W] / [1, H, W, 1] tensors that already hold class indices.
({int height, int width, Int32List classes}) segmentationClassMap(
  Float32List values,
  List<int> shape,
) {
  // Drop the batch dimension: [1, H, W, C] or [1, H, W].
  final dims = (shape.length == 4 || (shape.length == 3 && shape[0] == 1))
      ? shape.sublist(1)
      : shape;
  if (dims.length < 2) {
    throw PipelineException('decode_segmentation_mask', 'Unsupported mask shape $shape');
  }
  final h = dims[0], w = dims[1];
  final c = dims.length >= 3 ? dims[2] : 1;
  if (c == 1) {
    return (
      height: h,
      width: w,
      classes: Int32List.fromList([for (final v in values) v.round()]),
    );
  }
  return (height: h, width: w, classes: argmaxRows(values, c));
}
