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

/// A runtime whose model has more than one entry point (TFLite signatures),
/// such as the `encode` and `decode` halves of a speech model.
///
/// The model's default entry point is the [TensorRuntime] itself; the others
/// are reached by name.
abstract interface class MultiSignatureRuntime {
  /// The names of the model's signatures.
  List<String> get signatureKeys;

  /// The signature called [key] as a runtime of its own. Its inputs and
  /// outputs are in the signature's declared order and carry the signature's
  /// names (`args_0`, `output_0`, ...). It is owned by this runtime and closed
  /// with it. Throws when the model has no such signature.
  TensorRuntime signature(String key);
}
