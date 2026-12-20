import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:jacana_pipeline/jacana_pipeline.dart';

import 'litert_bindings.dart';

/// Thrown when the model cannot be loaded or run by LiteRT.
class LiteRtException implements Exception {
  final String message;

  LiteRtException(this.message);

  @override
  String toString() => 'LiteRtException: $message';
}

/// A [TensorRuntime] on the LiteRT C library, for desktop and server use.
class LiteRtRuntime implements TensorRuntime, MultiSignatureRuntime {
  final LiteRtBindings _api;
  Handle _model;
  Handle _interpreter;
  Handle _delegate;
  final Map<String, _SignatureRuntime> _signatures = {};

  LiteRtRuntime._(this._api, this._model, this._interpreter, this._delegate);

  /// Whether the model runs on the XNNPACK CPU delegate (as the Python
  /// interpreter does by default) or on the plain reference kernels.
  bool get accelerated => _delegate != nullptr;

  /// Loads [modelPath] with the LiteRT library at [libraryPath].
  factory LiteRtRuntime.open(
    String modelPath, {
    required String libraryPath,
    int threads = 4,
    bool xnnpack = true,
  }) {
    if (!File(modelPath).existsSync()) {
      throw LiteRtException('Model file not found: $modelPath');
    }
    final api = LiteRtBindings(DynamicLibrary.open(libraryPath));
    if (!LiteRtBindings.isUsable(api.library)) {
      throw LiteRtException('$libraryPath does not export the TFLite C API');
    }
    final path = modelPath.toNativeUtf8();
    final model = api.ModelCreateFromFile(path.cast());
    calloc.free(path);
    if (model == nullptr) {
      throw LiteRtException('Not a valid TFLite model: $modelPath');
    }
    final options = api.OptionsCreate();
    api.OptionsSetNumThreads(options, threads);
    // The C API does not apply XNNPACK on its own; without it models run
    // 4-20x slower than in the Python interpreter or on a phone.
    var delegate = nullptr.cast<Void>();
    if (xnnpack && api.hasXnnpack) {
      final delegateOptions = calloc<XnnpackOptions>()..ref = api.XnnpackOptionsDefault();
      delegateOptions.cast<Int32>().value = threads;
      delegate = api.XnnpackCreate(delegateOptions);
      calloc.free(delegateOptions);
      if (delegate != nullptr) api.OptionsAddDelegate(options, delegate);
    }
    final interpreter = api.InterpreterCreate(model, options);
    api.OptionsDelete(options);
    if (interpreter == nullptr) {
      if (delegate != nullptr) api.XnnpackDelete(delegate);
      api.ModelDelete(model);
      throw LiteRtException(
        'LiteRT could not create an interpreter for $modelPath '
        '(the model probably uses an operator this runtime does not have)',
      );
    }
    final runtime = LiteRtRuntime._(api, model, interpreter, delegate);
    try {
      runtime._check(api.AllocateTensors(interpreter), 'allocate tensors');
    } catch (_) {
      runtime.close();
      rethrow;
    }
    return runtime;
  }

  String get version => _api.Version().cast<Utf8>().toDartString();

  void _check(int status, String action) {
    if (status != 0) {
      throw LiteRtException('LiteRT failed to $action (status $status)');
    }
  }

  Handle get _handle => _interpreter == nullptr
      ? throw StateError('The runtime has been closed')
      : _interpreter;

  List<int> _shape(Handle tensor) =>
      [for (var d = 0; d < _api.TensorNumDims(tensor); d++) _api.TensorDim(tensor, d)];

  /// Model element types the engine has no dtype for are widened to one it
  /// has: bool → uint8, int16 → int32, float64 → float32.
  DType _dtype(Handle tensor) {
    final type = _api.TensorType(tensor);
    return switch (type) {
      TfLiteType.float32 || TfLiteType.float64 => DType.float32,
      TfLiteType.int32 || TfLiteType.int16 => DType.int32,
      TfLiteType.uint8 || TfLiteType.boolean => DType.uint8,
      TfLiteType.int8 => DType.int8,
      TfLiteType.int64 => DType.int64,
      _ => throw LiteRtException(
        "Tensor '${_name(tensor)}' has unsupported type ${TfLiteType.name(type)}",
      ),
    };
  }

  String _name(Handle tensor) {
    final name = _api.TensorName(tensor);
    return name == nullptr ? '' : name.cast<Utf8>().toDartString();
  }

  TensorInfo _info(Handle tensor) {
    final q = _api.TensorQuantizationParams(tensor);
    return TensorInfo(
      _name(tensor),
      _shape(tensor),
      _dtype(tensor),
      quant: QuantParams(q.scale, q.zeroPoint),
    );
  }

  @override
  List<TensorInfo> get inputs => [
    for (var i = 0; i < _api.InputTensorCount(_handle); i++) _info(_api.InputTensor(_handle, i)),
  ];

  @override
  List<TensorInfo> get outputs => [
    for (var i = 0; i < _api.OutputTensorCount(_handle); i++) _info(_api.OutputTensor(_handle, i)),
  ];

  @override
  List<Tensor> run(List<Tensor> inputs) {
    final count = _api.InputTensorCount(_handle);
    if (inputs.length != count) {
      throw LiteRtException('The model has $count inputs but ${inputs.length} were given');
    }

    var resized = false;
    for (var i = 0; i < count; i++) {
      final shape = inputs[i].shape;
      if (_sameShape(shape, _shape(_api.InputTensor(_handle, i)))) continue;
      final dims = calloc<Int32>(shape.length);
      dims.asTypedList(shape.length).setAll(0, shape);
      final status = _api.ResizeInputTensor(_handle, i, dims, shape.length);
      calloc.free(dims);
      _check(status, 'resize input $i to $shape');
      resized = true;
    }
    if (resized) _check(_api.AllocateTensors(_handle), 'allocate tensors');

    for (var i = 0; i < count; i++) {
      _write(_api.InputTensor(_handle, i), inputs[i]);
    }
    _check(_api.Invoke(_handle), 'run the model');
    return [
      for (var i = 0; i < _api.OutputTensorCount(_handle); i++) _read(_api.OutputTensor(_handle, i)),
    ];
  }

  static bool _sameShape(List<int> a, List<int> b) {
    if (a.length != b.length) return false;
    for (var i = 0; i < a.length; i++) {
      if (a[i] != b[i]) return false;
    }
    return true;
  }

  void _write(Handle tensor, Tensor value) {
    final name = _name(tensor);
    final expected = _dtype(tensor);
    if (value.dtype != expected) {
      throw LiteRtException("Input '$name' is ${expected.name} but was given ${value.dtype.name}");
    }
    final type = _api.TensorType(tensor);
    final TypedData data = switch (type) {
      TfLiteType.float64 => Float64List.fromList(value.data as Float32List),
      TfLiteType.int16 => Int16List.fromList(value.data as Int32List),
      _ => value.data,
    };
    final bytes = data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
    final size = _api.TensorByteSize(tensor);
    if (bytes.length != size) {
      throw LiteRtException(
        "Input '$name' needs $size bytes (shape ${_shape(tensor)}) but ${bytes.length} were given "
        '(shape ${value.shape})',
      );
    }
    _api.TensorData(tensor).asTypedList(size).setAll(0, bytes);
  }

  Tensor _read(Handle tensor) {
    final shape = _shape(tensor);
    final size = _api.TensorByteSize(tensor);
    final data = _api.TensorData(tensor);
    // Copy out of native memory: it is reused by the next invoke.
    final bytes = Uint8List.fromList(
      (data == nullptr || size == 0) ? const <int>[] : data.asTypedList(size),
    );
    final buffer = bytes.buffer;
    final type = _api.TensorType(tensor);
    final TypedData values = switch (type) {
      TfLiteType.float32 => buffer.asFloat32List(),
      TfLiteType.float64 => Float32List.fromList(buffer.asFloat64List()),
      TfLiteType.int32 => buffer.asInt32List(),
      TfLiteType.int16 => Int32List.fromList(buffer.asInt16List()),
      TfLiteType.uint8 || TfLiteType.boolean => bytes,
      TfLiteType.int8 => buffer.asInt8List(),
      TfLiteType.int64 => buffer.asInt64List(),
      _ => throw LiteRtException(
        "Output '${_name(tensor)}' has unsupported type ${TfLiteType.name(type)}",
      ),
    };
    final q = _api.TensorQuantizationParams(tensor);
    return Tensor(shape, _dtype(tensor), values, quant: QuantParams(q.scale, q.zeroPoint));
  }

  @override
  List<String> get signatureKeys => !_api.hasSignatures
      ? const []
      : [
          for (var i = 0; i < _api.SignatureCount(_handle); i++)
            _api.SignatureKey(_handle, i).cast<Utf8>().toDartString(),
        ];

  @override
  TensorRuntime signature(String key) {
    final existing = _signatures[key];
    if (existing != null) return existing;
    if (!signatureKeys.contains(key)) {
      throw LiteRtException("The model has no signature '$key'. Signatures: $signatureKeys");
    }
    final name = key.toNativeUtf8();
    final runner = _api.SignatureRunner(_handle, name.cast());
    calloc.free(name);
    if (runner == nullptr) {
      throw LiteRtException("LiteRT could not create a runner for signature '$key'");
    }
    _check(_api.SignatureAllocateTensors(runner), "allocate tensors for signature '$key'");
    return _signatures[key] = _SignatureRuntime(this, key, runner);
  }

  @override
  void close() {
    // Signature runners must go before the interpreter they belong to.
    for (final signature in _signatures.values) {
      _api.SignatureDelete(signature._runner);
    }
    _signatures.clear();
    if (_interpreter != nullptr) {
      _api.InterpreterDelete(_interpreter);
      _interpreter = nullptr;
    }
    // The delegate must outlive the interpreter that uses it.
    if (_delegate != nullptr) {
      _api.XnnpackDelete(_delegate);
      _delegate = nullptr;
    }
    if (_model != nullptr) {
      _api.ModelDelete(_model);
      _model = nullptr;
    }
  }
}

/// One signature of a model: the same tensors-in, tensors-out contract as the
/// model's default entry point, addressed by the signature's own names.
class _SignatureRuntime implements TensorRuntime {
  final LiteRtRuntime _owner;
  final String key;
  final Handle _runner;
  late final List<String> _inputNames = _names(_api.SignatureInputCount, _api.SignatureInputName);
  late final List<String> _outputNames = _names(_api.SignatureOutputCount, _api.SignatureOutputName);

  _SignatureRuntime(this._owner, this.key, this._runner);

  LiteRtBindings get _api => _owner._api;

  List<String> _names(int Function(Handle) count, Pointer<Char> Function(Handle, int) nameAt) =>
      [for (var i = 0; i < count(_runner); i++) nameAt(_runner, i).cast<Utf8>().toDartString()];

  Handle _tensor(String name, Handle Function(Handle, Pointer<Char>) lookup) {
    final native = name.toNativeUtf8();
    final tensor = lookup(_runner, native.cast());
    calloc.free(native);
    if (tensor == nullptr) {
      throw LiteRtException("Signature '$key' has no tensor '$name'");
    }
    return tensor;
  }

  TensorInfo _named(String name, Handle tensor) {
    final info = _owner._info(tensor);
    return TensorInfo(name, info.shape, info.dtype, quant: info.quant);
  }

  @override
  List<TensorInfo> get inputs =>
      [for (final name in _inputNames) _named(name, _tensor(name, _api.SignatureInputTensor))];

  @override
  List<TensorInfo> get outputs =>
      [for (final name in _outputNames) _named(name, _tensor(name, _api.SignatureOutputTensor))];

  @override
  List<Tensor> run(List<Tensor> inputs) {
    _owner._handle; // throws when the owner has been closed
    if (inputs.length != _inputNames.length) {
      throw LiteRtException(
        "Signature '$key' has ${_inputNames.length} inputs but ${inputs.length} were given",
      );
    }
    for (final (i, name) in _inputNames.indexed) {
      _owner._write(_tensor(name, _api.SignatureInputTensor), inputs[i]);
    }
    _owner._check(_api.SignatureInvoke(_runner), "run signature '$key'");
    return [for (final name in _outputNames) _owner._read(_tensor(name, _api.SignatureOutputTensor))];
  }

  /// Closed with the runtime that owns it.
  @override
  void close() {}
}
