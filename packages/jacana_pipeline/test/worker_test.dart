import 'dart:typed_data';

import 'package:image/image.dart' as img;
import 'package:jacana_pipeline/jacana_pipeline.dart';
import 'package:jacana_pipeline/worker.dart';
import 'package:test/test.dart';

/// Scores class 2 highest for a red image, class 0 otherwise.
class ColorRuntime implements TensorRuntime {
  @override
  List<TensorInfo> get inputs => const [TensorInfo('image', [1, 2, 2, 3], DType.uint8)];
  @override
  List<TensorInfo> get outputs => const [TensorInfo('scores', [1, 3], DType.float32)];

  @override
  List<Tensor> run(List<Tensor> inputs) {
    final red = inputs.single.toIntList().first > 200;
    return [Tensor([1, 3], DType.float32, Float32List.fromList(red ? [0, 0, 9] : [9, 0, 0]))];
  }

  @override
  void close() {}
}

/// An endless "language model": every step predicts token 4 ('a').
class BabbleRuntime implements TensorRuntime {
  @override
  List<TensorInfo> get inputs => const [TensorInfo('ids', [1, 4], DType.int32)];
  @override
  List<TensorInfo> get outputs => const [TensorInfo('logits', [1, 4, 5], DType.float32)];

  @override
  List<Tensor> run(List<Tensor> inputs) => [
    Tensor([1, 4, 5], DType.float32, Float32List.fromList([for (var i = 0; i < 4; i++) ...[0.0, 0.0, 0.0, 0.0, 5.0]])),
  ];

  @override
  void close() {}
}

TensorRuntime openColor() => ColorRuntime();
TensorRuntime openBabble() => BabbleRuntime();
TensorRuntime openBroken() => throw StateError('model file is corrupt');

const _vocab = '[PAD]\n[UNK]\n[CLS]\n[SEP]\na';

Map<String, dynamic> classifier() => {
  'metadata': [{'model_name': 'm', 'model_task': 'image_classification'}],
  'inputs': [{'name': 'image', 'shape': [1, 2, 2, 3], 'dtype': 'uint8'}],
  'outputs': [{'name': 'scores', 'shape': [1, 3], 'dtype': 'float32'}],
  'preprocessing': [{'input_name': 'image', 'expects_type': 'image', 'steps': []}],
  'postprocessing': [
    {'output_name': 'result', 'interpretation': 'classification_logits', 'source_tensors': ['scores'], 'steps': []},
  ],
};

Map<String, dynamic> babbler() => {
  'metadata': [{'model_name': 'lm', 'model_task': 'text_generation'}],
  'inputs': [{'name': 'ids', 'shape': [1, 4], 'dtype': 'int32'}],
  'outputs': [{'name': 'logits', 'shape': [1, 4, 5], 'dtype': 'float32'}],
  'preprocessing': [
    {'input_name': 'ids', 'expects_type': 'text', 'steps': [{'step': 'tokenize', 'params': {'add_special_tokens': false}}]},
  ],
  'postprocessing': [
    {
      'output_name': 'text',
      'interpretation': 'text_generation',
      'source_tensors': ['logits'],
      'steps': [
        {'step': 'generate', 'params': {'mode': 'autoregressive', 'max_new_tokens': 2000000, 'repetition_penalty': 1.0}},
        {'step': 'decode_tokens', 'params': {}},
      ],
    },
  ],
};

void main() {
  img.Image solid(int r) => img.fill(img.Image(width: 2, height: 2), color: img.ColorRgb8(r, 0, 0));

  test('runs pipelines in the worker isolate and returns typed results', () async {
    final worker = await PipelineWorker.spawn(
      PipelineWorkerSetup(config: classifier(), openRuntime: openColor, labels: const ['cat', 'dog', 'fish']),
    );
    expect(worker.inputs.single.name, 'image');
    final results = await Future.wait([
      worker.run({'image': solid(255)}),
      worker.run({'image': solid(0)}),
    ]);
    expect((results[0]['result'] as ClassificationOutput).classes.first.label, 'fish');
    expect((results[1]['result'] as ClassificationOutput).classes.first.label, 'cat');
    await worker.close();
    expect(() => worker.run({'image': solid(0)}), throwsStateError);
  });

  test('pipeline errors come back as PipelineException, and the worker keeps going', () async {
    final worker = await PipelineWorker.spawn(PipelineWorkerSetup(config: classifier(), openRuntime: openColor));
    await expectLater(
      worker.run({'image': 'not an image'}),
      throwsA(isA<PipelineException>().having((e) => e.message, 'message', contains('expects an image'))),
    );
    expect(await worker.run({'image': solid(0)}), contains('result'));
    await worker.close();
  });

  test('a bad config or a model that fails to load is reported by spawn', () async {
    final bad = classifier();
    (bad['postprocessing'] as List)[0]['interpretation'] = 'nonsense';
    await expectLater(
      PipelineWorker.spawn(PipelineWorkerSetup(config: bad, openRuntime: openColor)),
      throwsA(isA<PipelineException>().having((e) => e.message, 'message', contains("unknown interpretation 'nonsense'"))),
    );
    await expectLater(
      PipelineWorker.spawn(PipelineWorkerSetup(config: classifier(), openRuntime: openBroken)),
      throwsA(isA<StateError>().having((e) => e.message, 'message', contains('corrupt'))),
    );
  });

  test('a running generation can be cancelled and returns the text so far', () async {
    final worker = await PipelineWorker.spawn(
      PipelineWorkerSetup(config: babbler(), openRuntime: openBabble, vocabTxt: _vocab),
    );
    final pending = worker.run({'ids': 'a'});
    await Future<void>.delayed(const Duration(milliseconds: 200));
    worker.cancelGeneration();
    final text = (await pending.timeout(const Duration(seconds: 20)))['text'] as TextOutput;
    expect(text.tokenIds, isNotEmpty);
    expect(text.tokenIds!.length, lessThan(2000000));
    expect(text.text, startsWith('a a'));
    await worker.close();
  });

  test('close during a generation does not hang', () async {
    final worker = await PipelineWorker.spawn(
      PipelineWorkerSetup(config: babbler(), openRuntime: openBabble, vocabTxt: _vocab),
    );
    final pending = worker.run({'ids': 'a'}).then<Object?>((r) => r, onError: (Object e) => e);
    await Future<void>.delayed(const Duration(milliseconds: 100));
    await worker.close().timeout(const Duration(seconds: 20));
    expect(await pending.timeout(const Duration(seconds: 5)), isNotNull);
  });
}
