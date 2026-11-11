import 'dart:typed_data';

import 'package:image/image.dart' as img;

import 'errors.dart';
import 'outputs.dart';
import 'sequence.dart';
import 'tensor.dart';

const _pascalVoc = [
  [0, 0, 0], [128, 0, 0], [0, 128, 0], [128, 128, 0], [0, 0, 128], [128, 0, 128], [0, 128, 128],
  [128, 128, 128], [64, 0, 0], [192, 0, 0], [64, 128, 0], [192, 128, 0], [64, 0, 128], [192, 0, 128],
  [64, 128, 128], [192, 128, 128], [0, 64, 0], [128, 64, 0], [0, 192, 0], [128, 192, 0], [0, 64, 128], //
];

const _cityscapes = [
  [128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156], [190, 153, 153], [153, 153, 153],
  [250, 170, 30], [220, 220, 0], [107, 142, 35], [152, 251, 152], [70, 130, 180], [220, 20, 60],
  [255, 0, 0], [0, 0, 142], [0, 0, 70], [0, 60, 100], [0, 80, 100], [0, 0, 230], [119, 11, 32], //
];

/// An RGB color per class. Known color maps are extended with generated hues
/// when the model has more classes than the map defines.
List<List<int>> segmentationPalette(int numClasses, String? colorMap) {
  final base = switch (colorMap) {
    'pascal_voc' => _pascalVoc,
    'cityscapes' => _cityscapes,
    _ => const <List<int>>[],
  };
  return [
    for (var i = 0; i < numClasses || i < base.length; i++)
      i < base.length ? base[i] : _hueColor(i, numClasses),
  ];
}

List<int> _hueColor(int index, int count) {
  final hue = (index / (count <= 0 ? 1 : count)) * 360.0;
  final x = 1 - ((hue / 60) % 2 - 1).abs();
  final (r, g, b) = switch (hue) {
    < 60 => (1.0, x, 0.0),
    < 120 => (x, 1.0, 0.0),
    < 180 => (0.0, 1.0, x),
    < 240 => (0.0, x, 1.0),
    < 300 => (x, 0.0, 1.0),
    _ => (1.0, 0.0, x),
  };
  return [(r * 255).round(), (g * 255).round(), (b * 255).round()];
}

/// The `decode_segmentation_mask` step.
///
/// Accepts per-class scores ([1, H, W, C], or [1, C, H, W] when [argmaxAxis]
/// is 1) and tensors that already hold class indices ([1, H, W] / [1, H, W, 1]).
SegmentationOutput decodeSegmentation(
  Tensor tensor, {
  int? numClasses,
  int argmaxAxis = -1,
  String? colorMap,
  List<String>? labels,
}) {
  var shape = tensor.shape;
  final channelsFirst = shape.length == 4 && (argmaxAxis == 1 || argmaxAxis == -3);
  final scoreChannels = shape.length == 4 ? shape[channelsFirst ? 1 : 3] : 1;
  // Class indices must not be dequantized; scores must.
  var values = tensor.toFloat32(dequantize: scoreChannels > 1);
  if (channelsFirst) {
    final c = shape[1], h = shape[2], w = shape[3];
    final hwc = Float32List(values.length);
    for (var ch = 0; ch < c; ch++) {
      for (var i = 0; i < h * w; i++) {
        hwc[i * c + ch] = values[ch * h * w + i];
      }
    }
    values = hwc;
    shape = [shape[0], h, w, c];
  }
  final map = segmentationClassMap(values, shape);
  var classCount = numClasses ?? (scoreChannels > 1 ? scoreChannels : 0);
  if (classCount <= 0) {
    for (final c in map.classes) {
      if (c + 1 > classCount) classCount = c + 1;
    }
    classCount = classCount.clamp(1, 256);
  }
  return SegmentationOutput(
    height: map.height,
    width: map.width,
    classes: map.classes,
    numClasses: classCount,
    palette: segmentationPalette(classCount, colorMap),
    labels: labels,
  );
}

/// The `decode_image` step: a pixel tensor ([1, H, W, C] for "HWC",
/// [1, C, H, W] for "CHW") to an image.
img.Image decodeImageTensor(
  Tensor tensor, {
  String channelFormat = 'HWC',
  String valueRange = '0_1',
}) {
  final dims = tensor.shape.length == 4 ? tensor.shape.sublist(1) : tensor.shape;
  if (dims.length != 3) {
    throw PipelineException('decode_image', 'Expected an image tensor, got shape ${tensor.shape}');
  }
  final chw = channelFormat.toUpperCase() == 'CHW';
  final c = chw ? dims[0] : dims[2];
  final h = chw ? dims[1] : dims[0];
  final w = chw ? dims[2] : dims[1];
  final values = tensor.toFloat32();

  int toByte(double v) {
    final scaled = switch (valueRange) {
      'neg1_1' => (v + 1.0) / 2.0 * 255.0,
      '0_255' => v,
      '0_1' => v * 255.0,
      _ => throw PipelineException('decode_image', 'Unsupported value_range: $valueRange'),
    };
    return scaled.isNaN ? 0 : scaled.round().clamp(0, 255);
  }

  final image = img.Image(width: w, height: h);
  for (var y = 0; y < h; y++) {
    for (var x = 0; x < w; x++) {
      double at(int ch) => values[chw ? ch * h * w + y * w + x : (y * w + x) * c + ch];
      final r = toByte(at(0));
      image.setPixelRgb(x, y, r, c > 1 ? toByte(at(1)) : r, c > 2 ? toByte(at(2)) : r);
    }
  }
  return image;
}
