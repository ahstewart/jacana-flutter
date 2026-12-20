// tflite_flutter binds the C API's signature runners but has no Dart API for
// them, so the bindings are used directly.
// ignore_for_file: implementation_imports
import 'dart:ffi' as ffi;
import 'dart:io';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:jacana_pipeline/jacana_pipeline.dart' as jp;
import 'package:tflite_flutter/src/bindings/bindings.dart' show tfliteBinding;
import 'package:tflite_flutter/src/bindings/tensorflow_lite_bindings_generated.dart'
    show TfLiteInterpreter, TfLiteSignatureRunner, TfLiteTensor;
import 'package:tflite_flutter/tflite_flutter.dart';

/// Where a model comes from. Plain data, so it can be handed to the pipeline
/// worker isolate, which opens the model there and owns it.
class TfliteModelSource {
  /// A model file on disk (downloaded models).
  final String? path;

  /// The model's bytes (models bundled as Flutter assets).
  final Uint8List? bytes;
  final int threads;

  /// Adds the XNNPACK CPU delegate explicitly. See [TfliteFlutterRuntime].
  final bool xnnpack;

  const TfliteModelSource.file(String this.path, {this.threads = 4, this.xnnpack = false})
      : bytes = null;

  const TfliteModelSource.bytes(Uint8List this.bytes, {this.threads = 4, this.xnnpack = false})
      : path = null;

  jp.TensorRuntime open() => TfliteFlutterRuntime.open(this);
}

/// The app's model backend: the pipeline engine's [jp.TensorRuntime] on top
/// of tflite_flutter.
///
/// Tensors are exchanged as raw bytes straight to and from native memory, not
/// as nested Dart lists.
///
/// XNNPACK: the same LiteRT build runs models 4-20x faster on desktop with the
/// XNNPACK delegate than without it, and the C API does not always apply it by
/// default. If "Created TensorFlow Lite XNNPACK delegate for CPU" does not
/// show up in the device log when a model loads, pass `xnnpack: true`.
class TfliteFlutterRuntime implements jp.TensorRuntime, jp.MultiSignatureRuntime {
  final Interpreter _interpreter;
  final Map<String, _SignatureRuntime> _signatures = {};

  TfliteFlutterRuntime._(this._interpreter);

  ffi.Pointer<TfLiteInterpreter> get _native =>
      ffi.Pointer<TfLiteInterpreter>.fromAddress(_interpreter.address);

  /// Runs [body] against the signature part of the C API, which older
  /// TensorFlow Lite builds do not export.
  static T _withSignatureApi<T>(T Function() body) {
    try {
      return body();
    } on ArgumentError catch (e) {
      throw jp.PipelineException(
        'model',
        'This TensorFlow Lite build cannot call model signatures ($e)',
      );
    }
  }

  @override
  List<String> get signatureKeys => _withSignatureApi(() => [
    for (var i = 0; i < tfliteBinding.TfLiteInterpreterGetSignatureCount(_native); i++)
      tfliteBinding.TfLiteInterpreterGetSignatureKey(_native, i).cast<Utf8>().toDartString(),
  ]);

  @override
  jp.TensorRuntime signature(String key) {
    final existing = _signatures[key];
    if (existing != null) return existing;
    if (!signatureKeys.contains(key)) {
      throw jp.PipelineException(
        'model',
        "The model has no signature '$key'. Signatures: $signatureKeys",
      );
    }
    final name = key.toNativeUtf8();
    final runner = tfliteBinding.TfLiteInterpreterGetSignatureRunner(_native, name.cast());
    calloc.free(name);
    if (runner == ffi.nullptr ||
        tfliteBinding.TfLiteSignatureRunnerAllocateTensors(runner) != 0) {
      throw jp.PipelineException('model', "Could not prepare signature '$key'");
    }
    return _signatures[key] = _SignatureRuntime(key, runner);
  }

  factory TfliteFlutterRuntime.open(TfliteModelSource source) {
    final options = InterpreterOptions()..threads = source.threads;
    if (source.xnnpack) {
      try {
        options.addDelegate(
          XNNPackDelegate(options: XNNPackDelegateOptions(numThreads: source.threads)),
        );
      } on Object {
        // The delegate is an optimization; the default kernels still work.
      }
    }
    final interpreter = source.path != null
        ? Interpreter.fromFile(File(source.path!), options: options)
        : Interpreter.fromBuffer(source.bytes!, options: options);
    interpreter.allocateTensors();
    return TfliteFlutterRuntime._(interpreter);
  }

  /// Element types the engine has no dtype for are widened to one it has:
  /// bool → uint8, int16 → int32, float64 → float32.
  static jp.DType _dtype(Tensor tensor) => switch (tensor.type) {
    TensorType.float32 || TensorType.float64 => jp.DType.float32,
    TensorType.int32 || TensorType.int16 => jp.DType.int32,
    TensorType.uint8 || TensorType.boolean => jp.DType.uint8,
    TensorType.int8 => jp.DType.int8,
    TensorType.int64 => jp.DType.int64,
    _ => throw jp.PipelineException(
      'model',
      "Tensor '${tensor.name}' has unsupported type ${tensor.type.name}",
    ),
  };

  static jp.TensorInfo _info(Tensor tensor) {
    final q = tensor.params;
    return jp.TensorInfo(
      tensor.name,
      List<int>.of(tensor.shape),
      _dtype(tensor),
      quant: jp.QuantParams(q.scale, q.zeroPoint),
    );
  }

  @override
  List<jp.TensorInfo> get inputs => [for (final t in _interpreter.getInputTensors()) _info(t)];

  @override
  List<jp.TensorInfo> get outputs => [for (final t in _interpreter.getOutputTensors()) _info(t)];

  @override
  List<jp.Tensor> run(List<jp.Tensor> inputs) {
    var tensors = _interpreter.getInputTensors();
    if (inputs.length != tensors.length) {
      throw jp.PipelineException(
        'model',
        'The model has ${tensors.length} inputs but ${inputs.length} were given',
      );
    }

    var resized = false;
    for (var i = 0; i < inputs.length; i++) {
      if (_sameShape(inputs[i].shape, tensors[i].shape)) continue;
      _interpreter.resizeInputTensor(i, inputs[i].shape);
      resized = true;
    }
    if (resized) {
      _interpreter.allocateTensors();
      tensors = _interpreter.getInputTensors();
    }

    for (var i = 0; i < inputs.length; i++) {
      _write(tensors[i], inputs[i]);
    }
    _interpreter.invoke();
    return [for (final t in _interpreter.getOutputTensors()) _read(t)];
  }

  static bool _sameShape(List<int> a, List<int> b) {
    if (a.length != b.length) return false;
    for (var i = 0; i < a.length; i++) {
      if (a[i] != b[i]) return false;
    }
    return true;
  }

  static void _write(Tensor tensor, jp.Tensor value) {
    final expected = _dtype(tensor);
    if (value.dtype != expected) {
      throw jp.PipelineException(
        'model',
        "Input '${tensor.name}' is ${expected.name} but was given ${value.dtype.name}",
      );
    }
    final TypedData data = switch (tensor.type) {
      TensorType.float64 => Float64List.fromList(value.data as Float32List),
      TensorType.int16 => Int16List.fromList(value.data as Int32List),
      _ => value.data,
    };
    final bytes = data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
    if (bytes.length != tensor.numBytes()) {
      throw jp.PipelineException(
        'model',
        "Input '${tensor.name}' needs ${tensor.numBytes()} bytes (shape ${tensor.shape}) "
            'but ${bytes.length} were given (shape ${value.shape})',
      );
    }
    tensor.data = bytes;
  }

  static jp.Tensor _read(Tensor tensor) {
    // Copy out of native memory: it is reused by the next invoke.
    final bytes = Uint8List.fromList(tensor.data);
    final buffer = bytes.buffer;
    final TypedData values = switch (tensor.type) {
      TensorType.float32 => buffer.asFloat32List(),
      TensorType.float64 => Float32List.fromList(buffer.asFloat64List()),
      TensorType.int32 => buffer.asInt32List(),
      TensorType.int16 => Int32List.fromList(buffer.asInt16List()),
      TensorType.uint8 || TensorType.boolean => bytes,
      TensorType.int8 => buffer.asInt8List(),
      TensorType.int64 => buffer.asInt64List(),
      _ => throw jp.PipelineException(
        'model',
        "Output '${tensor.name}' has unsupported type ${tensor.type.name}",
      ),
    };
    final q = tensor.params;
    return jp.Tensor(
      List<int>.of(tensor.shape),
      _dtype(tensor),
      values,
      quant: jp.QuantParams(q.scale, q.zeroPoint),
    );
  }

  @override
  void close() {
    // Signature runners must go before the interpreter they belong to.
    for (final signature in _signatures.values) {
      tfliteBinding.TfLiteSignatureRunnerDelete(signature._runner);
    }
    _signatures.clear();
    _interpreter.close();
  }
}

/// One signature of a model, with tensors under the signature's own names.
class _SignatureRuntime implements jp.TensorRuntime {
  final String key;
  final ffi.Pointer<TfLiteSignatureRunner> _runner;
  late final List<String> _inputNames = [
    for (var i = 0; i < tfliteBinding.TfLiteSignatureRunnerGetInputCount(_runner); i++)
      tfliteBinding.TfLiteSignatureRunnerGetInputName(_runner, i).cast<Utf8>().toDartString(),
  ];
  late final List<String> _outputNames = [
    for (var i = 0; i < tfliteBinding.TfLiteSignatureRunnerGetOutputCount(_runner); i++)
      tfliteBinding.TfLiteSignatureRunnerGetOutputName(_runner, i).cast<Utf8>().toDartString(),
  ];

  _SignatureRuntime(this.key, this._runner);

  Tensor _tensor(
    String name,
    ffi.Pointer<TfLiteTensor> Function(ffi.Pointer<TfLiteSignatureRunner>, ffi.Pointer<ffi.Char>) lookup,
  ) {
    final native = name.toNativeUtf8();
    final tensor = lookup(_runner, native.cast());
    calloc.free(native);
    if (tensor == ffi.nullptr) {
      throw jp.PipelineException('model', "Signature '$key' has no tensor '$name'");
    }
    return Tensor(tensor);
  }

  Tensor _input(String name) => _tensor(name, tfliteBinding.TfLiteSignatureRunnerGetInputTensor);

  Tensor _output(String name) => _tensor(name, tfliteBinding.TfLiteSignatureRunnerGetOutputTensor);

  static jp.TensorInfo _named(String name, Tensor tensor) {
    final info = TfliteFlutterRuntime._info(tensor);
    return jp.TensorInfo(name, info.shape, info.dtype, quant: info.quant);
  }

  @override
  List<jp.TensorInfo> get inputs => [for (final name in _inputNames) _named(name, _input(name))];

  @override
  List<jp.TensorInfo> get outputs => [for (final name in _outputNames) _named(name, _output(name))];

  @override
  List<jp.Tensor> run(List<jp.Tensor> inputs) {
    if (inputs.length != _inputNames.length) {
      throw jp.PipelineException(
        'model',
        "Signature '$key' has ${_inputNames.length} inputs but ${inputs.length} were given",
      );
    }
    for (final (i, name) in _inputNames.indexed) {
      TfliteFlutterRuntime._write(_input(name), inputs[i]);
    }
    if (tfliteBinding.TfLiteSignatureRunnerInvoke(_runner) != 0) {
      throw jp.PipelineException('model', "Signature '$key' failed to run");
    }
    return [for (final name in _outputNames) TfliteFlutterRuntime._read(_output(name))];
  }

  /// Closed with the runtime that owns it.
  @override
  void close() {}
}
