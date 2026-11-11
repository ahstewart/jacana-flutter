import 'dart:async';

import 'tensor.dart';

/// A model input or output tensor as the runtime reports it.
class TensorInfo {
  final String name;
  final List<int> shape;
  final DType dtype;
  final QuantParams? quant;

  const TensorInfo(this.name, this.shape, this.dtype, {this.quant});

  Map<String, dynamic> toJson() => {
    'name': name,
    'shape': shape,
    'dtype': dtype.name,
    if (quant != null && quant!.isQuantized)
      'quantization': {'scale': quant!.scale, 'zero_point': quant!.zeroPoint},
  };

  @override
  String toString() => '$name ${dtype.name}$shape';
}

/// The model-execution backend the engine runs on.
///
/// The engine only ever talks to a model through this interface, so the same
/// pipeline code runs against tflite_flutter in the app and against the
/// LiteRT C library in jacana-cli.
abstract class TensorRuntime {
  /// Model inputs in tensor order, with their current shapes.
  List<TensorInfo> get inputs;

  /// Model outputs in tensor order. Shapes are only final after [run].
  List<TensorInfo> get outputs;

  /// Runs the model on [inputs] (one tensor per model input, in tensor order)
  /// and returns every output tensor, in tensor order. An input whose shape
  /// differs from the model's current one resizes that input first.
  FutureOr<List<Tensor>> run(List<Tensor> inputs);

  void close();
}
