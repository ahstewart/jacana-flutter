import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:image/image.dart' as img;
import 'package:jacana_pipeline/jacana_pipeline.dart';
import 'package:test/test.dart';

/// A model stand-in: records what it was fed and answers with [respond].
class FakeRuntime implements TensorRuntime {
  @override
  List<TensorInfo> inputs;
  @override
  final List<TensorInfo> outputs;
  final List<Tensor> Function(List<Tensor> inputs) respond;
  final List<List<Tensor>> calls = [];

  FakeRuntime(this.inputs, this.outputs, this.respond);

  @override
  List<Tensor> run(List<Tensor> inputs) {
    calls.add(List.of(inputs));
    return respond(inputs);
  }

  @override
  void close() {}
}

Tensor floats(List<int> shape, List<num> values) =>
    Tensor(shape, DType.float32, Float32List.fromList([for (final v in values) v.toDouble()]));

/// Tokens are single lowercase letters: a=1 … z=26, 0 pads, 27 ends.
class LetterTokenizer implements TextTokenizer {
  @override
  int get padId => 0;
  @override
  int? get eosId => 27;

  @override
  List<int> encode(String text, {int maxLength = 512, bool padding = true, bool truncation = true, bool addSpecialTokens = true}) {
    var ids = [for (final c in text.codeUnits) c - 96];
    if (truncation && ids.length > maxLength) ids = ids.sublist(0, maxLength);
    return [...ids, if (padding) ...List.filled(math.max(0, maxLength - ids.length), padId)];
  }

  @override
  String decode(List<int> tokenIds, {bool skipSpecialTokens = true}) =>
      String.fromCharCodes([for (final id in tokenIds) if (id >= 1 && id <= 26) id + 96]);
}

Map<String, dynamic> classifierConfig({
  String interpretation = 'classification_logits',
  List<Map<String, dynamic>> post = const [],
  List<int> shape = const [1, 2, 2, 3],
  List<Map<String, dynamic>>? pre,
}) => {
  'metadata': [{'model_name': 'm', 'model_task': 'image-classification'}],
  'inputs': [{'name': 'image', 'shape': shape, 'dtype': 'float32'}],
  'outputs': [{'name': 'scores', 'shape': [1, 3], 'dtype': 'float32'}],
  'preprocessing': [
    {
      'input_name': 'image',
      'expects_type': 'image',
      'steps': pre ??
          [
            {'step': 'resize_image', 'params': {'height': 2, 'width': 2}},
            {'step': 'format', 'params': {'target_dtype': 'float32'}},
          ],
    },
  ],
  'postprocessing': [
    {'output_name': 'result', 'interpretation': interpretation, 'source_tensors': ['scores'], 'steps': post},
  ],
};

img.Image solid(int r, int g, int b, {int size = 2}) =>
    img.fill(img.Image(width: size, height: size), color: img.ColorRgb8(r, g, b));

void main() {
  const labels = ['cat', 'dog', 'fish'];

  group('contract', () {
    test('the engine implements exactly the steps the contract defines', () {
      expect(PipelineEngine.preprocessSteps, contractPreprocessSteps.keys.toSet());
      expect(
        {...PipelineEngine.postprocessSteps, ...PipelineEngine.hostSteps},
        contractPostprocessSteps.keys.toSet(),
      );
    });

    test('contract.g.dart is generated from the current contract file', () {
      final result = Process.runSync(Platform.resolvedExecutable, ['run', 'tool/generate_contract.dart', '--check']);
      expect(result.exitCode, 0, reason: '${result.stdout}');
    });

    test('a config that breaks the contract is refused with every problem listed', () {
      final config = classifierConfig(post: [
        {'step': 'softmax', 'params': {}},
        {'step': 'decode_tokens', 'params': {}},
      ]);
      (config['postprocessing'] as List)[0]['source_tensors'] = ['nope'];
      final runtime = FakeRuntime(const [], const [], (_) => []);
      expect(
        () => PipelineEngine(spec: PipelineSpec.fromJson(config), runtime: runtime),
        throwsA(isA<PipelineException>()
            .having((e) => e.message, 'message', contains("unknown step 'softmax'"))
            .having((e) => e.message, 'message', contains("'decode_tokens' cannot be used with interpretation"))
            .having((e) => e.message, 'message', contains("'nope' is not a declared output"))),
      );
    });

    test('legacy spellings are normalized', () {
      final config = classifierConfig();
      (config['postprocessing'] as List)[0]['interpretation'] = 'Image_Segmentation_Masks';
      final spec = PipelineSpec.fromJson(config);
      expect(spec.modelTask, 'image_classification');
      expect(spec.postprocessing.single.interpretation, 'segmentation_mask');
    });
  });

  group('classification', () {
    PipelineEngine engine(Map<String, dynamic> config, List<num> output, {FakeRuntime? runtime}) => PipelineEngine(
      spec: PipelineSpec.fromJson(config),
      runtime: runtime ??
          FakeRuntime(
            const [TensorInfo('image', [1, 2, 2, 3], DType.float32)],
            const [TensorInfo('scores', [1, 3], DType.float32)],
            (_) => [floats([1, 3], output)],
          ),
      assets: const PipelineAssets(labels: labels),
    );

    test('logits get a softmax even when the config forgot the step', () async {
      final out = (await engine(classifierConfig(), [1, 3, 2]).run({'image': solid(0, 0, 0)}))['result'] as ClassificationOutput;
      expect(out.classes.first.label, 'dog');
      expect(out.scoreSum, closeTo(1, 1e-5));
      expect(checkInvariants(out), isEmpty);
    });

    test('probabilities are not softmaxed a second time', () async {
      final config = classifierConfig(post: [
        {'step': 'apply_activation', 'params': {'function': 'softmax'}},
        {'step': 'map_labels', 'params': {'top_k': 2}},
      ]);
      final out = (await engine(config, [0.1, 0.2, 0.7]).run({'image': solid(0, 0, 0)}))['result'] as ClassificationOutput;
      expect(out.classes.map((c) => c.label), ['fish', 'dog']);
      expect(out.classes.first.score, closeTo(0.7, 1e-6));
    });

    test('the model input dtype, not the config, decides how pixels are encoded', () async {
      final runtime = FakeRuntime(
        const [TensorInfo('image', [1, 2, 2, 3], DType.uint8)],
        const [TensorInfo('scores', [1, 3], DType.float32)],
        (_) => [floats([1, 3], [0, 1, 0])],
      );
      await engine(classifierConfig(), [], runtime: runtime).run({'image': solid(10, 20, 30)});
      final fed = runtime.calls.single.single;
      expect(fed.dtype, DType.uint8);
      expect(fed.data, [10, 20, 30, 10, 20, 30, 10, 20, 30, 10, 20, 30]);
    });

    test('NCHW models get channel-major data, normalized per channel', () async {
      final runtime = FakeRuntime(
        const [TensorInfo('image', [1, 3, 2, 2], DType.float32)],
        const [TensorInfo('scores', [1, 3], DType.float32)],
        (_) => [floats([1, 3], [0, 1, 0])],
      );
      final config = classifierConfig(shape: [1, 3, 2, 2], pre: [
        {'step': 'resize_image', 'params': {'height': 2, 'width': 2}},
        {'step': 'normalize', 'params': {'method': 'mean_stddev', 'mean': [0.0, 0.5, 1.0], 'stddev': [1.0, 0.5, 0.25]}},
        {'step': 'format', 'params': {'target_dtype': 'float32', 'data_layout': 'NCHW'}},
      ]);
      await engine(config, [], runtime: runtime).run({'image': solid(255, 255, 0)});
      final fed = runtime.calls.single.single;
      expect(fed.shape, [1, 3, 2, 2]);
      expect(fed.toFloat32(), [1, 1, 1, 1, 1, 1, 1, 1, -4, -4, -4, -4]);
    });

    test('declared tensors bind to the model by name when the names match', () async {
      final config = classifierConfig();
      (config['outputs'] as List).insert(0, {'name': 'aux', 'shape': [1, 1], 'dtype': 'float32'});
      final runtime = FakeRuntime(
        const [TensorInfo('image', [1, 2, 2, 3], DType.float32)],
        // The model lists its outputs in the opposite order to the config.
        const [TensorInfo('scores', [1, 3], DType.float32), TensorInfo('aux', [1, 1], DType.float32)],
        (_) => [floats([1, 3], [5, 0, 0]), floats([1, 1], [9])],
      );
      final out = (await engine(config, [], runtime: runtime).run({'image': solid(0, 0, 0)}))['result'] as ClassificationOutput;
      expect(out.numClasses, 3);
      expect(out.classes.first.label, 'cat');
    });

    test('quantized outputs are dequantized', () async {
      final runtime = FakeRuntime(
        const [TensorInfo('image', [1, 2, 2, 3], DType.float32)],
        const [TensorInfo('scores', [1, 3], DType.uint8)],
        (_) => [
          Tensor([1, 3], DType.uint8, Uint8List.fromList([0, 51, 204]), quant: const QuantParams(1 / 255, 0)),
        ],
      );
      final config = classifierConfig(interpretation: 'classification_probabilities');
      final out = (await engine(config, [], runtime: runtime).run({'image': solid(0, 0, 0)}))['result'] as ClassificationOutput;
      expect(out.classes.first.score, closeTo(0.8, 1e-6));
    });

    test('rejects inputs the pipeline does not declare, and missing ones', () {
      final e = engine(classifierConfig(), [1, 2, 3]);
      expect(() => e.run({'picture': solid(0, 0, 0)}), throwsA(isA<PipelineException>()));
      expect(() => e.run({}), throwsA(isA<PipelineException>().having((x) => x.message, 'message', contains("No value for model input 'image'"))));
    });
  });

  test('detection: roles come from the steps, in any order', () async {
    final config = {
      'metadata': [{'model_name': 'ssd', 'model_task': 'object_detection'}],
      'inputs': [{'name': 'image', 'shape': [1, 2, 2, 3], 'dtype': 'uint8'}],
      'outputs': [
        for (final n in ['out0', 'out1', 'out2', 'out3']) {'name': n, 'shape': [1, 2], 'dtype': 'float32'},
      ],
      'preprocessing': [{'input_name': 'image', 'expects_type': 'image', 'steps': []}],
      'postprocessing': [
        {
          'output_name': 'boxes',
          'interpretation': 'detection_boxes_scores_classes',
          'source_tensors': ['out0', 'out1', 'out2', 'out3'],
          'steps': [
            {'step': 'map_labels', 'params': {'class_tensor': 'out1'}},
            {'step': 'decode_boxes', 'params': {'box_tensor': 'out0'}},
            {'step': 'filter_by_score', 'params': {'threshold': 0.5, 'score_tensor': 'out2', 'num_detections_tensor': 'out3'}},
          ],
        },
      ],
    };
    final runtime = FakeRuntime(
      const [TensorInfo('x', [1, 2, 2, 3], DType.uint8)],
      [for (var i = 0; i < 4; i++) TensorInfo('y$i', const [1, 2], DType.float32)],
      (_) => [
        floats([1, 2, 4], [0.1, 0.2, 0.5, 0.6, 0, 0, 1, 1]),
        floats([1, 2], [1, 0]),
        floats([1, 2], [0.9, 0.3]),
        floats([1], [2]),
      ],
    );
    final trace = PipelineTrace();
    final engine = PipelineEngine(
      spec: PipelineSpec.fromJson(config),
      runtime: runtime,
      assets: const PipelineAssets(labels: labels),
      trace: trace,
    );
    final out = (await engine.run({'image': solid(1, 2, 3)}))['boxes'] as DetectionOutput;
    expect(out.detections.single.label, 'dog');
    expect(out.detections.single.toMap()['raw_box'], [closeTo(0.1, 1e-6), closeTo(0.2, 1e-6), closeTo(0.5, 1e-6), closeTo(0.6, 1e-6)]);
    expect(checkInvariants(out), isEmpty);
    // Names differ from the model's, so the trace records the positional binding.
    expect(trace.events.where((e) => '${e['message']}'.contains('binding by position')), hasLength(2));
    expect(jsonEncode(trace.events), isNotEmpty);
  });

  group('text', () {
    Map<String, dynamic> textConfig(List<Map<String, dynamic>> post, {List<int> inShape = const [1, 6]}) => {
      'metadata': [{'model_name': 'lm', 'model_task': 'text_generation'}],
      'inputs': [{'name': 'input_ids', 'shape': inShape, 'dtype': 'int32'}],
      'outputs': [{'name': 'logits', 'shape': [1, 6, 28], 'dtype': 'float32'}],
      'preprocessing': [
        {'input_name': 'input_ids', 'expects_type': 'text', 'steps': [{'step': 'tokenize', 'params': {'max_length': 6}}]},
      ],
      'postprocessing': [
        {'output_name': 'text', 'interpretation': 'text_generation', 'source_tensors': ['logits'], 'steps': post},
      ],
    };

    /// A "language model" whose next token is always previous + 1.
    List<Tensor> nextLetter(List<Tensor> inputs) {
      final ids = inputs.first.toIntList();
      final logits = Float32List(ids.length * 28);
      for (final (position, id) in ids.indexed) {
        logits[position * 28 + (id == 0 ? 0 : id + 1)] = 10;
      }
      return [Tensor([1, ids.length, 28], DType.float32, logits)];
    }

    test('autoregressive generation: right-padded, sliding window, stops at EOS', () async {
      final runtime = FakeRuntime(
        const [TensorInfo('input_ids', [1, 6], DType.int32), TensorInfo('attention_mask', [1, 6], DType.int64)],
        const [TensorInfo('logits', [1, 6, 28], DType.float32)],
        nextLetter,
      );
      final engine = PipelineEngine(
        spec: PipelineSpec.fromJson(textConfig([
          {'step': 'generate', 'params': {'mode': 'autoregressive', 'max_new_tokens': 50, 'repetition_penalty': 1.0}},
          {'step': 'decode_tokens', 'params': {}},
        ])),
        runtime: runtime,
        assets: PipelineAssets(tokenizer: LetterTokenizer()),
      );
      final out = (await engine.run({'input_ids': 'vw'}))['text'] as TextOutput;
      // v w → x y z, then token 27 (EOS) ends generation.
      expect(out.text, 'xyz');
      expect(checkInvariants(out), isEmpty);

      final first = runtime.calls.first;
      expect(first[0].toIntList(), [22, 23, 0, 0, 0, 0], reason: 'prompt is right-padded');
      expect(first[1].dtype, DType.int64);
      expect(first[1].toIntList(), [1, 1, 0, 0, 0, 0], reason: 'attention mask is derived, not asked for');
      expect(runtime.calls[1][0].toIntList(), [22, 23, 24, 0, 0, 0]);
      expect(runtime.calls[1][1].toIntList(), [1, 1, 1, 0, 0, 0]);
    });

    test('generation keeps only the most recent tokens once the window is full', () async {
      final runtime = FakeRuntime(
        const [TensorInfo('input_ids', [1, 3], DType.int32)],
        const [TensorInfo('logits', [1, 3, 28], DType.float32)],
        nextLetter,
      );
      final engine = PipelineEngine(
        spec: PipelineSpec.fromJson(textConfig([
          {'step': 'generate', 'params': {'mode': 'autoregressive', 'max_new_tokens': 4, 'repetition_penalty': 1.0}},
          {'step': 'decode_tokens', 'params': {}},
        ], inShape: [1, 3])),
        runtime: runtime,
        assets: PipelineAssets(tokenizer: LetterTokenizer()),
      );
      expect(((await engine.run({'input_ids': 'abc'}))['text'] as TextOutput).text, 'defg');
      expect(runtime.calls.last.first.toIntList(), [4, 5, 6]);
    });

    test('single-pass logits are argmaxed before decoding (previously flattened as IDs)', () async {
      final logits = Float32List(3 * 28);
      for (final (position, id) in [8, 9, 27].indexed) {
        logits[position * 28 + id] = 5;
      }
      final runtime = FakeRuntime(
        const [TensorInfo('input_ids', [1, 6], DType.int32)],
        const [TensorInfo('logits', [1, 3, 28], DType.float32)],
        (_) => [Tensor([1, 3, 28], DType.float32, logits)],
      );
      final engine = PipelineEngine(
        spec: PipelineSpec.fromJson(textConfig([{'step': 'decode_tokens', 'params': {}}])),
        runtime: runtime,
        assets: PipelineAssets(tokenizer: LetterTokenizer()),
      );
      expect(((await engine.run({'input_ids': 'ab'}))['text'] as TextOutput).text, 'hi');
    });

    test('a text pipeline without a tokenizer fails with a clear message', () {
      final engine = PipelineEngine(
        spec: PipelineSpec.fromJson(textConfig([{'step': 'decode_tokens', 'params': {}}])),
        runtime: FakeRuntime(const [TensorInfo('input_ids', [1, 6], DType.int32)], const [TensorInfo('logits', [1, 3, 28], DType.float32)], (_) => []),
      );
      expect(
        () => engine.run({'input_ids': 'ab'}),
        throwsA(isA<PipelineException>().having((e) => e.message, 'message', contains('No tokenizer loaded'))),
      );
    });
  });

  group('audio', () {
    /// 16-bit PCM WAV with an extra chunk before `data`, as real encoders write.
    Uint8List wav(List<int> samples, {int rate = 8000, int channels = 1}) {
      final out = BytesBuilder();
      void tag(String s) => out.add(s.codeUnits);
      void u32(int v) => out.add((ByteData(4)..setUint32(0, v, Endian.little)).buffer.asUint8List());
      void u16(int v) => out.add((ByteData(2)..setUint16(0, v, Endian.little)).buffer.asUint8List());
      final data = samples.length * 2;
      tag('RIFF');
      u32(4 + 24 + 12 + 8 + data);
      tag('WAVE');
      tag('fmt ');
      u32(16);
      u16(1);
      u16(channels);
      u32(rate);
      u32(rate * channels * 2);
      u16(channels * 2);
      u16(16);
      tag('LIST');
      u32(4);
      tag('INFO');
      tag('data');
      u32(data);
      for (final s in samples) {
        out.add((ByteData(2)..setInt16(0, s, Endian.little)).buffer.asUint8List());
      }
      return out.toBytes();
    }

    test('WAV decoding finds the data chunk and mixes down to mono', () {
      final audio = decodeWav(wav([16384, -16384, 8192, 8192], channels: 2));
      expect(audio.sampleRate, 8000);
      expect(audio.samples, [0, closeTo(0.25, 1e-6)]);
    });

    test('speech pipeline: resample to the model length, then CTC decode', () async {
      final config = {
        'metadata': [{'model_name': 'asr', 'model_task': 'automatic-speech-recognition'}],
        'inputs': [{'name': 'wave', 'shape': [1, 8], 'dtype': 'float32'}],
        'outputs': [{'name': 'logits', 'shape': [1, 4, 4], 'dtype': 'float32'}],
        'preprocessing': [
          {'input_name': 'wave', 'expects_type': 'audio', 'steps': [{'step': 'resample_audio', 'params': {'target_sample_rate': 16000}}]},
        ],
        'postprocessing': [
          {'output_name': 'text', 'interpretation': 'speech_recognition', 'source_tensors': ['logits'], 'steps': [{'step': 'ctc_decode', 'params': {}}]},
        ],
      };
      final frames = [1, 1, 0, 2];
      final logits = Float32List(16);
      for (final (t, id) in frames.indexed) {
        logits[t * 4 + id] = 1;
      }
      final runtime = FakeRuntime(
        const [TensorInfo('wave', [1, 8], DType.float32)],
        const [TensorInfo('logits', [1, 4, 4], DType.float32)],
        (_) => [Tensor([1, 4, 4], DType.float32, logits)],
      );
      final engine = PipelineEngine(
        spec: PipelineSpec.fromJson(config),
        runtime: runtime,
        assets: const PipelineAssets(vocabulary: ['<pad>', 'h', 'i', '|']),
      );
      final out = (await engine.run({'wave': wav([1000, 2000, -4000])}))['text'] as TextOutput;
      expect(out.text, 'hi');
      final fed = runtime.calls.single.single;
      expect(fed.shape, [1, 8]);
      // 8 kHz → 16 kHz doubles the samples; peak-normalized; zero-padded to 8.
      expect(fed.toFloat32().take(6), [0.25, 0.375, 0.5, closeTo(-0.25, 1e-6), -1, -1]);
    });
  });

  group('masks and images', () {
    test('segmentation scores with channels first use argmax_axis 1', () {
      // [1, C=2, H=1, W=2]: class 0 wins at x=0, class 1 at x=1.
      final out = decodeSegmentation(floats([1, 2, 1, 2], [0.9, 0.1, 0.2, 0.8]), argmaxAxis: 1);
      expect([out.height, out.width, out.numClasses], [1, 2, 2]);
      expect(out.classes, [0, 1]);
      expect(out.toImage().width, 2);
    });

    test('class-index masks are not dequantized', () {
      final mask = Tensor([1, 1, 2], DType.uint8, Uint8List.fromList([3, 7]), quant: const QuantParams(0.5, 1));
      final out = decodeSegmentation(mask, colorMap: 'pascal_voc');
      expect(out.classes, [3, 7]);
      expect(out.palette[3], [128, 128, 0]);
      expect(checkInvariants(out), isEmpty);
    });

    test('decode_image maps the value range to pixels', () {
      final image = decodeImageTensor(floats([1, 3, 1, 2], [-1, 1, 0, 0, 1, -1]), channelFormat: 'CHW', valueRange: 'neg1_1');
      final a = image.getPixel(0, 0), b = image.getPixel(1, 0);
      expect([a.r, a.g, a.b], [0, 128, 255]);
      expect([b.r, b.g, b.b], [255, 128, 0]);
    });
  });

  group('invariants', () {
    test('flag a double softmax and non-probabilities', () {
      final uniform = ClassificationOutput(
        'classification_logits',
        [for (var i = 0; i < 5; i++) Classification(i, 'c$i', 0.0026 - i * 1e-4)],
        numClasses: 1000,
        scoreSum: 1,
      );
      expect(checkInvariants(uniform).single.message, contains('softmax may have been applied twice'));

      const raw = ClassificationOutput('classification_probabilities', [Classification(0, 'a', 17.5), Classification(1, 'b', 3)], numClasses: 2, scoreSum: 20.5);
      expect(checkInvariants(raw).where((f) => f.isError), isNotEmpty);
    });

    test('flag boxes with no area and repetitive text', () {
      const flat = DetectionOutput([Detection(index: 0, classIndex: 0, label: 'x', score: 0.9, ymin: 0.5, xmin: 0.1, ymax: 0.5, xmax: 0.4)]);
      expect(checkInvariants(flat).single.message, contains('no area'));
      final loop = TextOutput('text_generation', 'the the the', tokenIds: List.filled(20, 5));
      expect(checkInvariants(loop).single.severity, 'warning');
      expect(checkInvariants(const TextOutput('text_generation', '  ')).single.isError, isTrue);
    });
  });
}
