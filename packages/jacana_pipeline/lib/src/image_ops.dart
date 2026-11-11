import 'dart:typed_data';

import 'package:image/image.dart' as img;

import 'errors.dart';
import 'tensor.dart';

enum DataLayout {
  nhwc,
  nchw;

  static DataLayout parse(String value) => switch (value.toLowerCase()) {
    'nhwc' => DataLayout.nhwc,
    'nchw' => DataLayout.nchw,
    _ => throw ArgumentError('Unsupported data layout: $value'),
  };
}

/// Spatial geometry of an image input tensor.
class ImageGeometry {
  final int height;
  final int width;
  final int channels;
  final DataLayout layout;

  const ImageGeometry(this.height, this.width, this.channels, this.layout);

  List<int> get shape => layout == DataLayout.nhwc
      ? [1, height, width, channels]
      : [1, channels, height, width];

  /// Derives geometry from a rank-4 input shape.
  ///
  /// The channel axis is the one holding 1, 3 or 4. When both candidate axes
  /// qualify (e.g. [1, 3, 3, 3]) or neither does, [hint] decides.
  static ImageGeometry fromShape(List<int> shape, {DataLayout? hint}) {
    if (shape.length != 4) {
      throw PipelineException(
        'format',
        'Image inputs must be rank 4, got shape $shape',
      );
    }
    bool isChannels(int d) => d == 1 || d == 3 || d == 4;
    final lastIsC = isChannels(shape[3]);
    final secondIsC = isChannels(shape[1]);
    final DataLayout layout;
    if (lastIsC && !secondIsC) {
      layout = DataLayout.nhwc;
    } else if (secondIsC && !lastIsC) {
      layout = DataLayout.nchw;
    } else {
      layout = hint ?? DataLayout.nhwc;
    }
    return layout == DataLayout.nhwc
        ? ImageGeometry(shape[1], shape[2], shape[3], layout)
        : ImageGeometry(shape[2], shape[3], shape[1], layout);
  }
}

/// Maps a raw 0-255 pixel channel value to the model's expected float value.
abstract class Normalization {
  const Normalization();

  double apply(double pixel, int channel);

  /// Builds a normalization from a `normalize` step's params.
  factory Normalization.fromParams(Map<String, dynamic> params) {
    final method = (params['method'] as String?) ?? 'mean_stddev';
    switch (method) {
      case 'mean_stddev':
        final mean = _doubles(params['mean']) ?? const [0.485, 0.456, 0.406];
        final std = _doubles(params['stddev']) ?? const [0.229, 0.224, 0.225];
        return MeanStdNormalization(mean, std);
      case 'scale_shift':
        final scale = (params['scale'] as num?)?.toDouble();
        final shift = (params['shift'] as num?)?.toDouble() ?? 0.0;
        if (scale == null) {
          throw PipelineException('normalize', "scale_shift requires 'scale'");
        }
        return ScaleShiftNormalization(scale, shift);
      case 'scale_div':
        final value = (params['value'] as num?)?.toDouble() ?? 255.0;
        return ScaleShiftNormalization(1.0 / value, 0.0);
      case 'normalize_uniform':
        // Legacy Dart-only method: (pixel - mean) / stddev on raw 0-255 values.
        final mean = (params['mean'] as num?)?.toDouble() ?? 127.5;
        final std = (params['stddev'] as num?)?.toDouble() ?? 127.5;
        return ScaleShiftNormalization(1.0 / std, -mean / std);
      default:
        throw PipelineException('normalize', 'Unknown normalize method: $method');
    }
  }

  static List<double>? _doubles(Object? v) =>
      v is List ? [for (final e in v) (e as num).toDouble()] : null;
}

/// (pixel / 255 - mean[c]) / std[c]. A single-element mean/std applies to all
/// channels. Means above 1 are taken to be in 0-255 space (e.g. [127.5]).
class MeanStdNormalization extends Normalization {
  final List<double> mean;
  final List<double> std;

  MeanStdNormalization(this.mean, this.std) {
    if (mean.isEmpty || std.isEmpty) {
      throw PipelineException('normalize', 'mean and stddev must be non-empty');
    }
    if (std.any((s) => s == 0)) {
      throw PipelineException('normalize', 'stddev must not contain 0');
    }
  }

  bool get _rawSpace => mean.any((m) => m > 1.0) || std.any((s) => s > 1.0);

  @override
  double apply(double pixel, int channel) {
    final m = mean[channel < mean.length ? channel : 0];
    final s = std[channel < std.length ? channel : 0];
    final x = _rawSpace ? pixel : pixel / 255.0;
    return (x - m) / s;
  }
}

/// pixel * scale + shift (pixel in 0-255).
class ScaleShiftNormalization extends Normalization {
  final double scale;
  final double shift;

  const ScaleShiftNormalization(this.scale, this.shift);

  @override
  double apply(double pixel, int channel) => pixel * scale + shift;
}

/// Resizes [image] to the geometry's height and width if needed.
///
/// Bilinear sampling reads only the four nearest source pixels, so shrinking a
/// photo by a large factor aliases badly and shifts the model's scores. When
/// the image is being reduced by 2× or more it is therefore area-averaged,
/// which is what the antialiased resizes used in training pipelines do.
img.Image resizeToGeometry(
  img.Image image,
  ImageGeometry geometry, {
  img.Interpolation interpolation = img.Interpolation.linear,
}) {
  if (image.width == geometry.width && image.height == geometry.height) {
    return image;
  }
  final shrinking = image.width >= geometry.width * 2 || image.height >= geometry.height * 2;
  return img.copyResize(
    image,
    width: geometry.width,
    height: geometry.height,
    interpolation: interpolation == img.Interpolation.linear && shrinking
        ? img.Interpolation.average
        : interpolation,
  );
}

/// Converts an image into an input tensor.
///
/// This is the single place where channel order, normalization, dtype,
/// quantization and memory layout are applied, so they cannot get out of step
/// with each other.
///
/// * float32: `normalization(pixel)`, or pixel / 255 when no normalization.
/// * uint8: raw pixels, unless both normalization and quantization params are
///   known, in which case the normalized value is quantized.
/// * int8: the normalized value (default pixel / 255) is quantized with
///   [quant]; without quant params, pixel - 128 is used.
Tensor imageToTensor(
  img.Image image,
  ImageGeometry geometry, {
  DType dtype = DType.float32,
  Normalization? normalization,
  String colorOrder = 'RGB',
  QuantParams? quant,
}) {
  if (dtype == DType.int32 || dtype == DType.int64) {
    throw PipelineException('format', '${dtype.name} image inputs are not supported');
  }
  final src = resizeToGeometry(image, geometry);
  final h = geometry.height, w = geometry.width, c = geometry.channels;
  final order = _channelOrder(colorOrder, c);

  final count = h * w * c;
  final out = switch (dtype) {
    DType.float32 => Float32List(count),
    DType.uint8 => Uint8List(count),
    DType.int8 => Int8List(count),
    DType.int32 || DType.int64 => throw StateError('unreachable'),
  } as List<num>;

  final isQuant = quant != null && quant.isQuantized;
  final nchw = geometry.layout == DataLayout.nchw;

  for (var y = 0; y < h; y++) {
    for (var x = 0; x < w; x++) {
      final p = src.getPixel(x, y);
      final rgba = [p.r.toDouble(), p.g.toDouble(), p.b.toDouble(), p.a.toDouble()];
      final luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2];
      for (var ch = 0; ch < c; ch++) {
        final raw = order == null ? luminance : rgba[order[ch]];
        final idx = nchw ? ch * h * w + y * w + x : (y * w + x) * c + ch;
        switch (dtype) {
          case DType.float32:
            out[idx] = normalization?.apply(raw, ch) ?? raw / 255.0;
          case DType.uint8:
            out[idx] = (normalization != null && isQuant)
                ? quant.quantize(normalization.apply(raw, ch), min: 0, max: 255)
                : raw.round().clamp(0, 255);
          case DType.int8:
            final real = normalization?.apply(raw, ch) ?? raw / 255.0;
            out[idx] = isQuant
                ? quant.quantize(real, min: -128, max: 127)
                : (raw.round() - 128).clamp(-128, 127);
          case DType.int32 || DType.int64:
            break;
        }
      }
    }
  }
  return Tensor(geometry.shape, dtype, out as TypedData, quant: quant);
}

/// Source channel for each tensor channel, or null to use luminance for all.
List<int>? _channelOrder(String colorOrder, int channels) {
  final order = colorOrder.toUpperCase();
  if (channels == 1) return null;
  return switch (order) {
    'GRAYSCALE' || 'GRAY' => null,
    'RGB' || 'RGBA' => const [0, 1, 2, 3],
    'BGR' || 'BGRA' => const [2, 1, 0, 3],
    'ARGB' => const [3, 0, 1, 2],
    _ => throw PipelineException('format', 'Unsupported color space: $colorOrder'),
  };
}
