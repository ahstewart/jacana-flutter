import 'dart:math' as math;
import 'dart:typed_data';

import 'package:jacana_pipeline/jacana_pipeline.dart';
import 'package:test/test.dart';

/// A 16-bit mono WAV file holding [samples] (in [-1, 1]).
Uint8List wav(List<double> samples, {int rate = 16000}) {
  final bytes = ByteData(44 + samples.length * 2);
  void tag(int at, String id) {
    for (final (i, c) in id.codeUnits.indexed) {
      bytes.setUint8(at + i, c);
    }
  }

  tag(0, 'RIFF');
  bytes.setUint32(4, 36 + samples.length * 2, Endian.little);
  tag(8, 'WAVE');
  tag(12, 'fmt ');
  bytes.setUint32(16, 16, Endian.little);
  bytes.setUint16(20, 1, Endian.little);
  bytes.setUint16(22, 1, Endian.little);
  bytes.setUint32(24, rate, Endian.little);
  bytes.setUint32(28, rate * 2, Endian.little);
  bytes.setUint16(32, 2, Endian.little);
  bytes.setUint16(34, 16, Endian.little);
  tag(36, 'data');
  bytes.setUint32(40, samples.length * 2, Endian.little);
  for (final (i, s) in samples.indexed) {
    bytes.setInt16(44 + i * 2, (s * 32767).round(), Endian.little);
  }
  return bytes.buffer.asUint8List();
}

List<double> tone(int count, double hz, {int rate = 16000, double amplitude = 0.5}) =>
    [for (var n = 0; n < count; n++) amplitude * math.sin(2 * math.pi * hz * n / rate)];

/// A model stand-in that records what it was fed.
class FakeRuntime implements TensorRuntime {
  @override
  final List<TensorInfo> inputs;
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

/// An encoder with a `decode` signature beside it.
class FakeSpeechModel extends FakeRuntime implements MultiSignatureRuntime {
  final FakeRuntime decoder;

  FakeSpeechModel(super.inputs, super.outputs, super.respond, this.decoder);

  @override
  List<String> get signatureKeys => const ['encode', 'decode'];

  @override
  TensorRuntime signature(String key) => key == 'decode' ? decoder : throw ArgumentError(key);
}

/// Token n decodes to the n-th word; 0 ends the text, 9 is a control token.
class WordTokenizer implements TextTokenizer {
  static const words = ['', 'ask', 'not', 'what', 'your', 'country', 'can', 'do', 'for', '<|0.00|>'];

  @override
  int get padId => 0;
  @override
  int? get eosId => 0;

  @override
  List<int> encode(String text, {int maxLength = 512, bool padding = true, bool truncation = true, bool addSpecialTokens = true}) =>
      throw UnimplementedError();

  @override
  String decode(List<int> tokenIds, {bool skipSpecialTokens = true}) =>
      [for (final id in tokenIds) if (id > 0 && id < words.length) ' ${words[id]}'].join();
}

Map<String, dynamic> speechConfig({
  required List<int> inputShape,
  required Map<String, dynamic> pre,
  required List<Map<String, dynamic>> post,
  List<int> outputShape = const [1, 6],
  String outputDtype = 'int32',
}) => {
  'metadata': [{'model_name': 'asr', 'model_task': 'automatic_speech_recognition'}],
  'inputs': [{'name': 'audio', 'shape': inputShape, 'dtype': 'float32'}],
  'outputs': [{'name': 'out', 'shape': outputShape, 'dtype': outputDtype}],
  'preprocessing': [
    {'input_name': 'audio', 'expects_type': 'audio', 'steps': [pre]},
  ],
  'postprocessing': [
    {'output_name': 'text', 'interpretation': 'speech_recognition', 'source_tensors': ['out'], 'steps': post},
  ],
};

void main() {
  group('resampling', () {
    double rms(Iterable<double> values) =>
        math.sqrt(values.map((v) => v * v).reduce((a, b) => a + b) / values.length);

    test('downsampling keeps what the new rate can hold and removes what it cannot', () {
      // 48 kHz → 16 kHz: 1 kHz survives; 15 kHz would alias to 1 kHz without a filter.
      final low = resample(Float32List.fromList(tone(4800, 1000, rate: 48000)), 48000, 16000);
      final high = resample(Float32List.fromList(tone(4800, 15000, rate: 48000)), 48000, 16000);
      expect(low.length, 1600);
      expect(rms(low.skip(100).take(1400)), closeTo(0.5 / math.sqrt2, 0.02));
      expect(rms(high.skip(100).take(1400)), lessThan(0.02));
    });

    test('upsampling interpolates linearly', () {
      expect(resample(Float32List.fromList([0, 1, 0]), 8000, 16000), [0, 0.5, 1, 0.5, 0, 0]);
    });
  });

  group('windows', () {
    test('audio that fits is one window; a sliver at the end is dropped', () {
      expect(audioWindows(Float32List(100), 160, sampleRate: 16), [(0, 100)]);
      // 5 samples past the window at 16 kHz is far less than a quarter second.
      final samples = Float32List.fromList(tone(16005, 440));
      expect(audioWindows(samples, 16000, sampleRate: 16000).length, 1);
    });

    test('a long recording is cut where it is quietest, not mid-word', () {
      // 1 s of tone, 0.2 s of silence starting at 0.7 s, then tone again.
      final samples = Float32List.fromList([
        ...tone(11200, 440), ...List.filled(3200, 0.0), ...tone(14400, 440), //
      ]);
      final windows = audioWindows(samples, 16000, sampleRate: 16000);
      expect(windows.length, 2);
      expect(windows.first.$2, inInclusiveRange(11200 + 400, 14400 - 400));
      expect(windows.last, (windows.first.$2, samples.length));
      // Every sample is in exactly one window.
      expect(audioWindow(samples, windows.last.$1, windows.last.$2, 20000).length, 20000);
    });
  });

  test('word error rate ignores case and punctuation', () {
    expect(wordErrorRate('Ask not what your country can do', 'ask not, what your country can do.'), 0);
    expect(wordErrorRate('ask not what your country', 'ask what your county'), closeTo(2 / 5, 1e-9));
    expect(wordErrorRate('one two', ''), 1);
  });

  group('log_mel_spectrogram step', () {
    for (final shape in [
      [1, 80, 100],
      [1, 100, 80],
    ]) {
      test('fills a $shape input and decodes the token IDs the model returns', () async {
        final runtime = FakeRuntime(
          [TensorInfo('audio', shape, DType.float32)],
          const [TensorInfo('out', [1, 6], DType.int32)],
          // Whisper-style output: a control token, words, end-of-text, padding.
          (_) => [Tensor.ints([1, 6], [9, 1, 2, 0, 5, 5], DType.int32)],
        );
        final engine = PipelineEngine(
          spec: PipelineSpec.fromJson(speechConfig(
            inputShape: shape,
            pre: {'step': 'log_mel_spectrogram', 'params': {}},
            post: [{'step': 'decode_tokens', 'params': {}}],
          )),
          runtime: runtime,
          assets: PipelineAssets(tokenizer: WordTokenizer()),
        );
        // Half a second of tone in a one-second window.
        final out = (await engine.run({'audio': wav(tone(8000, 440))}))['text'] as TextOutput;
        expect(out.text, 'ask not');

        final fed = runtime.calls.single.single;
        expect(fed.shape, shape);
        final bandsFirst = shape[1] == 80;
        double at(int band, int frame) =>
            fed.toFloat32()[bandsFirst ? band * 100 + frame : frame * 80 + band];
        // 440 Hz lands in a low band while the tone lasts, and nowhere after it.
        final loudest = [for (var b = 0; b < 80; b++) at(b, 20)].reduce(math.max);
        expect(at(11, 20), closeTo(loudest, 0.2));
        expect(at(70, 20), lessThan(loudest - 1));
        expect(at(11, 90), lessThan(loudest - 1.5));
      });
    }

    test('a spectrogram input that is not bands x frames is rejected', () async {
      final runtime = FakeRuntime(
        const [TensorInfo('audio', [1, 16000], DType.float32)],
        const [TensorInfo('out', [1, 6], DType.int32)],
        (_) => throw StateError('not reached'),
      );
      final engine = PipelineEngine(
        spec: PipelineSpec.fromJson(speechConfig(
          inputShape: [1, 16000],
          pre: {'step': 'log_mel_spectrogram', 'params': {}},
          post: [{'step': 'decode_tokens', 'params': {}}],
        )),
        runtime: runtime,
        assets: PipelineAssets(tokenizer: WordTokenizer()),
      );
      await expectLater(
        engine.run({'audio': wav(tone(100, 440))}),
        throwsA(isA<PipelineException>().having((e) => e.step, 'step', 'log_mel_spectrogram')),
      );
    });
  });

  test('audio longer than the model window is transcribed window by window', () async {
    var call = 0;
    final runtime = FakeRuntime(
      const [TensorInfo('audio', [1, 16000], DType.float32)],
      const [TensorInfo('out', [1, 6], DType.int32)],
      (_) => [
        Tensor.ints([1, 6], call++ == 0 ? [1, 2, 0, 0, 0, 0] : [3, 4, 5, 0, 0, 0], DType.int32),
      ],
    );
    final engine = PipelineEngine(
      spec: PipelineSpec.fromJson(speechConfig(
        inputShape: [1, 16000],
        pre: {'step': 'resample_audio', 'params': {'normalize': false}},
        post: [{'step': 'decode_tokens', 'params': {}}],
      )),
      runtime: runtime,
      assets: PipelineAssets(tokenizer: WordTokenizer()),
    );
    final out = (await engine.run({'audio': wav(tone(28000, 440))}))['text'] as TextOutput;
    expect(out.text, 'ask not what your country');
    expect(out.tokenIds, [1, 2, 3, 4, 5]);
    expect(runtime.calls.length, 2);
    // The second window holds the rest of the recording, then silence.
    final second = runtime.calls[1].single.toFloat32();
    expect(second.length, 16000);
    expect(second.last, 0);
  });

  group('encoder_decoder generation', () {
    const vocab = 10, length = 8;

    /// Scores "the token after position p is script[p]" for every position.
    FakeRuntime decoderSaying(List<int> script) => FakeRuntime(
      const [
        TensorInfo('args_0', [1, 4, 2], DType.float32),
        TensorInfo('args_1', [1, length], DType.int32),
        TensorInfo('args_2', [1, 1, length, length], DType.float32),
      ],
      const [TensorInfo('output_0', [1, length, vocab], DType.float32)],
      (_) {
        final logits = Float32List(length * vocab);
        for (var p = 0; p < length; p++) {
          logits[p * vocab + (p < script.length ? script[p] : 0)] = 5;
        }
        return [Tensor([1, length, vocab], DType.float32, logits)];
      },
    );

    PipelineEngine engineFor(FakeRuntime decoder, {Map<String, dynamic> generate = const {}}) => PipelineEngine(
      spec: PipelineSpec.fromJson(speechConfig(
        inputShape: [1, 16000],
        outputShape: [1, 4, 2],
        outputDtype: 'float32',
        pre: {'step': 'resample_audio', 'params': {'normalize': false}},
        post: [
          {
            'step': 'generate',
            'params': {'mode': 'encoder_decoder', 'decoder_start_token_ids': [8, 9], 'eos_token_id': 0, ...generate},
          },
          {'step': 'decode_tokens', 'params': {}},
        ],
      )),
      runtime: FakeSpeechModel(
        const [TensorInfo('audio', [1, 16000], DType.float32)],
        const [TensorInfo('out', [1, 4, 2], DType.float32)],
        (_) => [Tensor([1, 4, 2], DType.float32, Float32List.fromList([1, 2, 3, 4, 5, 6, 7, 8]))],
        decoder,
      ),
      assets: PipelineAssets(tokenizer: WordTokenizer()),
    );

    test('runs the encoder once and the decoder signature until end-of-text', () async {
      // After the two start tokens (positions 0, 1): ask, not, what, then stop.
      final decoder = decoderSaying([7, 1, 2, 3, 0]);
      final engine = engineFor(decoder);
      final out = (await engine.run({'audio': wav(tone(1600, 440))}))['text'] as TextOutput;
      expect(out.text, 'ask not what');
      expect(out.tokenIds, [1, 2, 3]);

      expect((engine.runtime as FakeSpeechModel).calls.length, 1);
      expect(decoder.calls.length, 4);
      final first = decoder.calls.first, last = decoder.calls.last;
      // Encoder output, the token buffer so far (unused slots hold end-of-text),
      // and a causal mask: free on and below the diagonal, blocked above.
      expect(first[0].toFloat32(), [1, 2, 3, 4, 5, 6, 7, 8]);
      expect(first[1].toIntList(), [8, 9, 0, 0, 0, 0, 0, 0]);
      expect(last[1].toIntList(), [8, 9, 1, 2, 3, 0, 0, 0]);
      final mask = first[2].toFloat32();
      expect(first[2].shape, [1, 1, length, length]);
      expect(mask[0], 0);
      expect(mask[1], lessThan(-1e8));
      expect(mask[length + 1], 0);
      expect(mask[length], 0);
    });

    test('stops at max_new_tokens and at the size of the token buffer', () async {
      final endless = [for (var i = 0; i < length; i++) 1 + i % 5];
      var out = (await engineFor(decoderSaying(endless), generate: {'max_new_tokens': 2})
          .run({'audio': wav(tone(1600, 440))}))['text'] as TextOutput;
      expect(out.tokenIds!.length, 2);
      out = (await engineFor(decoderSaying(endless)).run({'audio': wav(tone(1600, 440))}))['text'] as TextOutput;
      expect(out.tokenIds!.length, length - 2);
    });

    test('a model without the decoder signature is reported clearly', () async {
      final engine = engineFor(decoderSaying([0]), generate: {'decoder_signature': 'decoder_with_past'});
      await expectLater(
        engine.run({'audio': wav(tone(1600, 440))}),
        throwsA(isA<PipelineException>().having((e) => e.message, 'message', contains('decoder_with_past'))),
      );
    });
  });
}
