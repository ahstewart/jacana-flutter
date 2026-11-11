// Times raw model execution on the LiteRT runtime: `dart run tool/bench.dart <model.tflite>`.
import 'dart:typed_data';

import 'package:jacana_cli/src/litert_locator.dart';
import 'package:jacana_cli/src/litert_runtime.dart';
import 'package:jacana_pipeline/jacana_pipeline.dart';

void main(List<String> args) {
  final runtime = LiteRtRuntime.open(args[0], libraryPath: LiteRtLocator().locate()!);
  final inputs = [
    for (final info in runtime.inputs)
      Tensor(info.shape, info.dtype, switch (info.dtype) {
        DType.float32 => Float32List(info.shape.fold(1, (a, b) => a * b)),
        DType.uint8 => Uint8List(info.shape.fold(1, (a, b) => a * b)),
        DType.int8 => Int8List(info.shape.fold(1, (a, b) => a * b)),
        DType.int32 => Int32List(info.shape.fold(1, (a, b) => a * b)),
        DType.int64 => Int64List(info.shape.fold(1, (a, b) => a * b)),
      }),
  ];
  runtime.run(inputs);
  final clock = Stopwatch()..start();
  const runs = 5;
  for (var i = 0; i < runs; i++) {
    runtime.run(inputs);
  }
  print('${clock.elapsedMilliseconds / runs} ms per run (${runtime.outputs.length} outputs)');
  runtime.close();
}
