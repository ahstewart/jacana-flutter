import 'dart:typed_data';

/// Element types the engine can exchange with a model.
enum DType {
  float32,
  uint8,
  int8,
  int32,
  int64;

  bool get isInteger => this != DType.float32;

  static DType parse(String value) => switch (value.toLowerCase()) {
    'float32' => DType.float32,
    'uint8' => DType.uint8,
    'int8' => DType.int8,
    'int32' => DType.int32,
    'int64' => DType.int64,
    _ => throw ArgumentError('Unsupported dtype: $value'),
  };
}

/// Affine quantization parameters: real = (q - zeroPoint) * scale.
class QuantParams {
  final double scale;
  final int zeroPoint;

  const QuantParams(this.scale, this.zeroPoint);

  /// TFLite reports scale 0 for tensors that are not quantized.
  bool get isQuantized => scale != 0;

  double dequantize(num q) => (q - zeroPoint) * scale;

  int quantize(double real, {required int min, required int max}) =>
      (real / scale + zeroPoint).round().clamp(min, max);
}

/// A flat, row-major tensor with its shape, dtype and optional quantization.
class Tensor {
  final List<int> shape;
  final DType dtype;

  /// Float32List, Uint8List, Int8List, Int32List or Int64List matching [dtype].
  final TypedData data;
  final QuantParams? quant;

  Tensor(this.shape, this.dtype, this.data, {this.quant}) {
    if (_numElements(shape) != length) {
      throw ArgumentError('Shape $shape does not match $length elements');
    }
  }

  int get length => switch (data) {
    Float32List d => d.length,
    Uint8List d => d.length,
    Int8List d => d.length,
    Int32List d => d.length,
    Int64List d => d.length,
    _ => throw StateError('Unsupported tensor data ${data.runtimeType}'),
  };

  List<num> get _values => data as List<num>;

  /// Values as float32, dequantized when the tensor is quantized.
  Float32List toFloat32({bool dequantize = true}) {
    if (data is Float32List) return data as Float32List;
    final q = quant;
    final values = _values;
    final out = Float32List(values.length);
    for (var i = 0; i < values.length; i++) {
      out[i] = (dequantize && q != null && q.isQuantized)
          ? q.dequantize(values[i])
          : values[i].toDouble();
    }
    return out;
  }

  /// Values as ints (e.g. token IDs or class indices).
  List<int> toIntList() =>
      [for (final v in _values) v is int ? v : v.round()];

  /// Nested List form expected by tflite_flutter's run APIs.
  List toNested() => _nest(_values, shape);

  /// Builds a tensor from tflite_flutter's nested-list output.
  factory Tensor.fromNested(Object nested, DType dtype, {QuantParams? quant}) {
    final shape = <int>[];
    Object? cursor = nested;
    while (cursor is List) {
      shape.add(cursor.length);
      if (cursor.isEmpty) break;
      cursor = cursor.first;
    }
    final flat = <num>[];
    void walk(Object? node) {
      if (node is List) {
        for (final child in node) {
          walk(child);
        }
      } else if (node is num) {
        flat.add(node);
      } else {
        throw ArgumentError('Non-numeric tensor element: ${node.runtimeType}');
      }
    }

    walk(nested);
    return Tensor(shape, dtype, _typed(flat, dtype), quant: quant);
  }

  static TypedData _typed(List<num> values, DType dtype) => switch (dtype) {
    DType.float32 => Float32List.fromList([for (final v in values) v.toDouble()]),
    DType.uint8 => Uint8List.fromList([for (final v in values) v.toInt()]),
    DType.int8 => Int8List.fromList([for (final v in values) v.toInt()]),
    DType.int32 => Int32List.fromList([for (final v in values) v.toInt()]),
    DType.int64 => Int64List.fromList([for (final v in values) v.toInt()]),
  };

  /// An integer tensor (token IDs, masks) of [dtype] int32 or int64.
  factory Tensor.ints(List<int> shape, List<int> values, DType dtype) =>
      Tensor(shape, dtype, _typed(values, dtype));

  /// A copy of this tensor's values under a new [shape].
  Tensor reshaped(List<int> shape) => Tensor(shape, dtype, data, quant: quant);

  /// min / max / mean of the (dequantized) values, for traces.
  ({double min, double max, double mean}) stats() {
    final values = toFloat32();
    if (values.isEmpty) return (min: 0, max: 0, mean: 0);
    var lo = values[0], hi = values[0], sum = 0.0;
    for (final v in values) {
      if (v < lo) lo = v;
      if (v > hi) hi = v;
      sum += v;
    }
    return (min: lo, max: hi, mean: sum / values.length);
  }

  static int _numElements(List<int> shape) =>
      shape.fold(1, (a, b) => a * b);

  static List _nest(List<num> flat, List<int> shape) {
    if (shape.length <= 1) return List<num>.from(flat);
    final stride = _numElements(shape.sublist(1));
    return [
      for (var i = 0; i < shape[0]; i++)
        _nest(flat.sublist(i * stride, (i + 1) * stride), shape.sublist(1)),
    ];
  }
}
