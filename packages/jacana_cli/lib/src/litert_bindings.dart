// Minimal dart:ffi bindings to the TensorFlow Lite / LiteRT C API
// (tensorflow/lite/core/c/c_api.h). Only what the runtime needs.
// ignore_for_file: non_constant_identifier_names
import 'dart:ffi';

final class TfLiteQuantizationParams extends Struct {
  @Float()
  external double scale;

  @Int32()
  external int zeroPoint;
}

/// TfLiteType values from c_api_types.h.
abstract final class TfLiteType {
  static const float32 = 1;
  static const int32 = 2;
  static const uint8 = 3;
  static const int64 = 4;
  static const string = 5;
  static const boolean = 6;
  static const int16 = 7;
  static const int8 = 9;
  static const float16 = 10;
  static const float64 = 11;

  static String name(int type) => switch (type) {
    float32 => 'float32',
    int32 => 'int32',
    uint8 => 'uint8',
    int64 => 'int64',
    string => 'string',
    boolean => 'bool',
    int16 => 'int16',
    int8 => 'int8',
    float16 => 'float16',
    float64 => 'float64',
    _ => 'type$type',
  };
}

typedef Handle = Pointer<Void>;

/// Storage for a TfLiteXNNPackDelegateOptions value.
///
/// The real struct's fields differ between LiteRT versions, so it is treated
/// as opaque bytes: only its first field (`int32_t num_threads`) is touched.
/// It is deliberately larger than any version of the struct; like the real
/// one it is returned through memory on every ABI, so the size mismatch is
/// harmless.
final class XnnpackOptions extends Struct {
  @Array(16)
  external Array<Uint64> words;
}

class LiteRtBindings {
  final DynamicLibrary library;

  LiteRtBindings(this.library);

  /// True when [library] exports the interpreter C API.
  static bool isUsable(DynamicLibrary library) =>
      library.providesSymbol('TfLiteInterpreterCreate') &&
      library.providesSymbol('TfLiteModelCreateFromFile');

  late final Version = library
      .lookupFunction<Pointer<Char> Function(), Pointer<Char> Function()>('TfLiteVersion');

  late final ModelCreateFromFile = library
      .lookupFunction<Handle Function(Pointer<Char>), Handle Function(Pointer<Char>)>('TfLiteModelCreateFromFile');
  late final ModelDelete =
      library.lookupFunction<Void Function(Handle), void Function(Handle)>('TfLiteModelDelete');

  late final OptionsCreate =
      library.lookupFunction<Handle Function(), Handle Function()>('TfLiteInterpreterOptionsCreate');
  late final OptionsSetNumThreads = library
      .lookupFunction<Void Function(Handle, Int32), void Function(Handle, int)>('TfLiteInterpreterOptionsSetNumThreads');
  late final OptionsDelete =
      library.lookupFunction<Void Function(Handle), void Function(Handle)>('TfLiteInterpreterOptionsDelete');

  late final InterpreterCreate = library
      .lookupFunction<Handle Function(Handle, Handle), Handle Function(Handle, Handle)>('TfLiteInterpreterCreate');
  late final InterpreterDelete =
      library.lookupFunction<Void Function(Handle), void Function(Handle)>('TfLiteInterpreterDelete');
  late final AllocateTensors =
      library.lookupFunction<Int32 Function(Handle), int Function(Handle)>('TfLiteInterpreterAllocateTensors');
  late final Invoke =
      library.lookupFunction<Int32 Function(Handle), int Function(Handle)>('TfLiteInterpreterInvoke');
  late final ResizeInputTensor = library.lookupFunction<
      Int32 Function(Handle, Int32, Pointer<Int32>, Int32),
      int Function(Handle, int, Pointer<Int32>, int)>('TfLiteInterpreterResizeInputTensor');

  late final InputTensorCount =
      library.lookupFunction<Int32 Function(Handle), int Function(Handle)>('TfLiteInterpreterGetInputTensorCount');
  late final InputTensor = library
      .lookupFunction<Handle Function(Handle, Int32), Handle Function(Handle, int)>('TfLiteInterpreterGetInputTensor');
  late final OutputTensorCount =
      library.lookupFunction<Int32 Function(Handle), int Function(Handle)>('TfLiteInterpreterGetOutputTensorCount');
  late final OutputTensor = library
      .lookupFunction<Handle Function(Handle, Int32), Handle Function(Handle, int)>('TfLiteInterpreterGetOutputTensor');

  /// The XNNPACK CPU delegate, when the library exports it.
  bool get hasXnnpack =>
      library.providesSymbol('TfLiteXNNPackDelegateOptionsDefault') &&
      library.providesSymbol('TfLiteXNNPackDelegateCreate') &&
      library.providesSymbol('TfLiteXNNPackDelegateDelete') &&
      library.providesSymbol('TfLiteInterpreterOptionsAddDelegate');

  late final XnnpackOptionsDefault = library
      .lookupFunction<XnnpackOptions Function(), XnnpackOptions Function()>('TfLiteXNNPackDelegateOptionsDefault');
  late final XnnpackCreate = library.lookupFunction<
      Handle Function(Pointer<XnnpackOptions>),
      Handle Function(Pointer<XnnpackOptions>)>('TfLiteXNNPackDelegateCreate');
  late final XnnpackDelete =
      library.lookupFunction<Void Function(Handle), void Function(Handle)>('TfLiteXNNPackDelegateDelete');
  late final OptionsAddDelegate = library
      .lookupFunction<Void Function(Handle, Handle), void Function(Handle, Handle)>('TfLiteInterpreterOptionsAddDelegate');

  /// Signatures (named entry points), when the library exports them.
  bool get hasSignatures =>
      library.providesSymbol('TfLiteInterpreterGetSignatureCount') &&
      library.providesSymbol('TfLiteInterpreterGetSignatureRunner') &&
      library.providesSymbol('TfLiteSignatureRunnerInvoke');

  late final SignatureCount =
      library.lookupFunction<Int32 Function(Handle), int Function(Handle)>('TfLiteInterpreterGetSignatureCount');
  late final SignatureKey = library.lookupFunction<
      Pointer<Char> Function(Handle, Int32),
      Pointer<Char> Function(Handle, int)>('TfLiteInterpreterGetSignatureKey');
  late final SignatureRunner = library.lookupFunction<
      Handle Function(Handle, Pointer<Char>),
      Handle Function(Handle, Pointer<Char>)>('TfLiteInterpreterGetSignatureRunner');
  late final SignatureInputCount =
      library.lookupFunction<Size Function(Handle), int Function(Handle)>('TfLiteSignatureRunnerGetInputCount');
  late final SignatureInputName = library.lookupFunction<
      Pointer<Char> Function(Handle, Int32),
      Pointer<Char> Function(Handle, int)>('TfLiteSignatureRunnerGetInputName');
  late final SignatureInputTensor = library.lookupFunction<
      Handle Function(Handle, Pointer<Char>),
      Handle Function(Handle, Pointer<Char>)>('TfLiteSignatureRunnerGetInputTensor');
  late final SignatureOutputCount =
      library.lookupFunction<Size Function(Handle), int Function(Handle)>('TfLiteSignatureRunnerGetOutputCount');
  late final SignatureOutputName = library.lookupFunction<
      Pointer<Char> Function(Handle, Int32),
      Pointer<Char> Function(Handle, int)>('TfLiteSignatureRunnerGetOutputName');
  late final SignatureOutputTensor = library.lookupFunction<
      Handle Function(Handle, Pointer<Char>),
      Handle Function(Handle, Pointer<Char>)>('TfLiteSignatureRunnerGetOutputTensor');
  late final SignatureAllocateTensors =
      library.lookupFunction<Int32 Function(Handle), int Function(Handle)>('TfLiteSignatureRunnerAllocateTensors');
  late final SignatureInvoke =
      library.lookupFunction<Int32 Function(Handle), int Function(Handle)>('TfLiteSignatureRunnerInvoke');
  late final SignatureDelete =
      library.lookupFunction<Void Function(Handle), void Function(Handle)>('TfLiteSignatureRunnerDelete');

  late final TensorType =
      library.lookupFunction<Int32 Function(Handle), int Function(Handle)>('TfLiteTensorType');
  late final TensorNumDims =
      library.lookupFunction<Int32 Function(Handle), int Function(Handle)>('TfLiteTensorNumDims');
  late final TensorDim =
      library.lookupFunction<Int32 Function(Handle, Int32), int Function(Handle, int)>('TfLiteTensorDim');
  late final TensorByteSize =
      library.lookupFunction<Size Function(Handle), int Function(Handle)>('TfLiteTensorByteSize');
  late final TensorData =
      library.lookupFunction<Pointer<Uint8> Function(Handle), Pointer<Uint8> Function(Handle)>('TfLiteTensorData');
  late final TensorName =
      library.lookupFunction<Pointer<Char> Function(Handle), Pointer<Char> Function(Handle)>('TfLiteTensorName');
  late final TensorQuantizationParams = library.lookupFunction<
      TfLiteQuantizationParams Function(Handle),
      TfLiteQuantizationParams Function(Handle)>('TfLiteTensorQuantizationParams');
}
