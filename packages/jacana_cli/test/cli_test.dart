import 'dart:convert';
import 'dart:io';

import 'package:jacana_cli/src/assets.dart';
import 'package:jacana_cli/src/cli.dart';
import 'package:jacana_cli/src/litert_locator.dart';
import 'package:jacana_pipeline/jacana_pipeline.dart' show parseLabels;
import 'package:test/test.dart';

/// End-to-end runs of the two models bundled with the app, on the real LiteRT
/// runtime. Skipped when LiteRT is not installed (`pip install ai-edge-litert`).
void main() {
  const assets = '../../assets';
  const classifier = '$assets/mobilenetv4_conv_small.e2400_r224_in1k_float32.tflite';
  const detector = '$assets/ssd_mobilenet_v1_objectdetection.tflite';
  const cat = '$assets/images/michael-sum-LEpfefQf4rU-unsplash.jpg';
  const gpt2 = '.fixtures/gpt2';

  final library = LiteRtLocator().locate();
  final skip = library == null
      ? 'LiteRT library not found (pip install ai-edge-litert)'
      : (File(classifier).existsSync() ? null : 'bundled app models not found');

  Future<(int, Map<String, dynamic>)> run(List<String> args) async {
    final out = StringBuffer();
    final code = await runCli([...args, '--json'], out: out, err: StringBuffer());
    return (code, jsonDecode(out.toString()) as Map<String, dynamic>);
  }

  group('with LiteRT', () {
    test('inspect reports the real tensor names, shapes and quantization', () async {
      final (code, report) = await run(['inspect', '--model', detector]);
      expect(code, ExitCode.ok);
      final input = (report['inputs'] as List).single as Map;
      expect(input['name'], 'normalized_input_image_tensor');
      expect(input['shape'], [1, 300, 300, 3]);
      expect(input['dtype'], 'uint8');
      expect(input['quantization'], {'scale': 0.0078125, 'zero_point': 128});
      expect(report['outputs'], hasLength(4));
    });

    test('the bundled classifier recognises the cat', () async {
      final (code, report) = await run([
        'run', '--model', classifier, '--config', '$assets/mobilenet_imageclass.yaml',
        '--image', cat, '--expect-label', 'cat', '--trace', //
      ]);
      expect(code, ExitCode.ok, reason: jsonEncode(report));
      final result = (report['results'] as Map)['classification_result'] as Map;
      final top = (result['classes'] as List).first as Map;
      expect(top['label'], anyOf('tiger cat', 'tabby'));
      expect(top['confidence'], greaterThan(0.3));
      expect(result['score_sum'], closeTo(1, 1e-3));
      expect(report['findings'], isEmpty);
      // ImageNet normalization puts the input roughly in [-2.2, 2.7].
      final input = (report['trace'] as List).firstWhere((e) => e['stage'] == 'preprocess') as Map;
      expect(input['shape'], [1, 224, 224, 3]);
      expect(input['min'], inInclusiveRange(-2.2, -1.0));
      expect(input['max'], inInclusiveRange(1.0, 2.7));
    });

    test('the bundled detector finds the cat', () async {
      final (code, report) = await run([
        'run', '--model', detector, '--config', '$assets/mobilenet_objectdetect.yaml',
        '--image', cat, '--expect-label', 'cat', //
      ]);
      expect(code, ExitCode.ok, reason: jsonEncode(report));
      final detections = ((report['results'] as Map)['detection_results'] as Map)['detections'] as List;
      final best = detections.first as Map;
      expect(best['label'], 'cat');
      final box = (best['raw_box'] as List).cast<num>();
      expect(box[0] < box[2] && box[1] < box[3], isTrue);
      expect(box.every((v) => v >= 0 && v <= 1), isTrue);
    });

    test('a wrong coordinate format is caught by the expected box', () async {
      final config = readConfig('$assets/mobilenet_objectdetect.yaml');
      (config['postprocessing'] as List)[0]['coordinate_format'] = 'normalized_cx_cy_w_h';
      final file = File('${Directory.systemTemp.createTempSync('jacana').path}/swapped.json')
        ..writeAsStringSync(jsonEncode(config));
      const box = '0.16,0.17,0.83,0.81';
      final labels = ['--labels', '$assets/coco-labels-91.txt'];
      final (good, _) = await run([
        'run', '--model', detector, '--config', '$assets/mobilenet_objectdetect.yaml',
        '--image', cat, '--expect-label', 'cat', '--expect-box', box, //
      ]);
      expect(good, ExitCode.ok);
      final (bad, report) = await run([
        'run', '--model', detector, '--config', file.path, ...labels,
        '--image', cat, '--expect-label', 'cat', '--expect-box', box, //
      ]);
      expect(bad, ExitCode.badOutput);
      expect(jsonEncode(report['findings']), contains('coordinate_format'));
    });

    test('a wrong answer exits with the bad-output code', () async {
      final (code, report) = await run([
        'run', '--model', classifier, '--config', '$assets/mobilenet_imageclass.yaml',
        '--image', cat, '--expect-label', 'submarine', //
      ]);
      expect(code, ExitCode.badOutput);
      expect(report['ok'], isFalse);
      expect(((report['findings'] as List).single as Map)['message'], contains("'submarine'"));
    });

    test('a config that does not fit the model fails at a named stage', () async {
      final config = readConfig('$assets/mobilenet_imageclass.yaml');
      (config['postprocessing'] as List)[0]['steps'] = [
        {'step': 'decode_tokens', 'params': <String, dynamic>{}},
      ];
      final file = File('${Directory.systemTemp.createTempSync('jacana').path}/bad.json')
        ..writeAsStringSync(jsonEncode(config));
      final (code, report) = await run(['run', '--model', classifier, '--config', file.path, '--image', cat]);
      expect(code, ExitCode.failed);
      expect((report['error'] as Map)['stage'], 'config');
      expect((report['error'] as Map)['message'], contains("'decode_tokens' cannot be used"));
    });

    test('a file that is not a model fails at load', () async {
      final (code, report) = await run(['run', '--model', cat, '--config', '$assets/mobilenet_imageclass.yaml', '--image', cat]);
      expect(code, ExitCode.failed);
      expect((report['error'] as Map)['stage'], 'load');
    });
  }, skip: skip);

  test('GPT-2 generates text autoregressively (13 model outputs, 1 declared)', () async {
    final (code, report) = await run([
      'run', '--model', '$gpt2/64-8bits.tflite', '--config', 'test/fixtures/gpt2_pipeline.json',
      '--tokenizer', '$gpt2/tokenizer.json', '--text', 'The capital of France is', //
    ]);
    expect(code, ExitCode.ok, reason: jsonEncode(report));
    final result = (report['results'] as Map)['generated_text'] as Map;
    expect(result['num_tokens'], 24);
    // Real words separated by spaces, not token soup.
    expect((result['text'] as String).trim().split(' ').length, greaterThan(8));
    expect(report['findings'], isEmpty);
  }, skip: library == null || !File('$gpt2/64-8bits.tflite').existsSync()
      ? 'GPT-2 fixture not present (python tool/fetch_fixtures.py)'
      : null, timeout: const Timeout(Duration(minutes: 3)));

  test('YOLOv8 int8: channels-first boxes and scores, dequantized, with NMS', () async {
    final (code, report) = await run([
      'run', '--model', '.fixtures/yolov8n/yolov8n-det-int8.tflite', '--config', 'test/fixtures/yolov8n_pipeline.json',
      '--labels', '.fixtures/yolov8n/labels.txt', '--image', cat, //
    ]);
    expect(code, ExitCode.ok, reason: jsonEncode(report));
    final detections = ((report['results'] as Map)['detections'] as Map)['detections'] as List;
    // One cat: NMS has removed the duplicates a raw YOLO head produces.
    expect(detections.map((d) => d['label']), ['cat']);
    final box = ((detections.single as Map)['raw_box'] as List).cast<num>();
    expect(box[2] - box[0], inInclusiveRange(0.5, 0.8));
    expect(box[3] - box[1], inInclusiveRange(0.5, 0.8));
  }, skip: library == null || !File('.fixtures/yolov8n/yolov8n-det-int8.tflite').existsSync()
      ? 'YOLOv8 fixture not present (python tool/fetch_fixtures.py)'
      : null);

  test('DeepLab w8a8: a class-index mask is not dequantized or argmaxed again', () async {
    final (code, report) = await run([
      'run', '--model', '.fixtures/deeplab/DeepLabV3-ResNet50_w8a8.tflite', '--config', 'test/fixtures/deeplab_pipeline.json',
      '--labels', 'test/fixtures/pascal_voc_labels.txt', '--image', cat, '--expect-label', 'cat', //
    ]);
    expect(code, ExitCode.ok, reason: jsonEncode(report));
    final pixels = ((report['results'] as Map)['segmentation_mask'] as Map)['class_pixels'] as Map;
    expect(pixels.keys.toSet(), {'background', 'cat'});
    expect(pixels['cat'] / (520 * 520), inInclusiveRange(0.2, 0.45));
  }, skip: library == null || !File('.fixtures/deeplab/DeepLabV3-ResNet50_w8a8.tflite').existsSync()
      ? 'DeepLab fixture not present (python tool/fetch_fixtures.py)'
      : null);

  group('speech', () {
    const clip = 'test/fixtures/speech.wav';
    const said = 'And so my fellow Americans, ask not what your country can do for you, '
        'ask what you can do for your country.';

    Future<Map<String, dynamic>> transcribe(String folder, String model, {List<String> more = const []}) async {
      final (code, report) = await run([
        'run', '--model', '.fixtures/$folder/$model', '--config', 'test/fixtures/${folder}_pipeline.json',
        '--tokenizer', '.fixtures/$folder/tokenizer.json', '--audio', clip, '--expect-transcript', said, ...more, //
      ]);
      expect(code, ExitCode.ok, reason: jsonEncode(report));
      expect(report['findings'], isEmpty);
      return report;
    }

    String? missing(String folder, String model) =>
        library == null || !File('.fixtures/$folder/$model').existsSync()
            ? 'speech fixture not present (python tool/fetch_fixtures.py)'
            : null;

    test('Whisper with generation in the graph: mel spectrogram in, token IDs out', () async {
      final report = await transcribe('whisper_tiny_en', 'whisper-tiny.en.tflite');
      final text = ((report['results'] as Map)['transcript'] as Map)['text'] as String;
      // Timestamp markers the model emits are not part of the transcript.
      expect(text, isNot(contains('<|')));
      expect(text, startsWith('And so'));
    }, skip: missing('whisper_tiny_en', 'whisper-tiny.en.tflite'), timeout: const Timeout(Duration(minutes: 3)));

    test('Whisper as encode / decode signatures: the engine runs the decoding loop', () async {
      final report = await transcribe('whisper_litert', 'whisper_tiny_30s_i8.tflite', more: ['--trace']);
      final decode = (report['trace'] as List).singleWhere((e) => e['stage'] == 'generate') as Map;
      expect(decode['start_ids'], [50258, 50259, 50359, 50363]);
    }, skip: missing('whisper_litert', 'whisper_tiny_30s_i8.tflite'), timeout: const Timeout(Duration(minutes: 3)));

    test('Moonshine: raw waveform in, 11 s of speech through a 5 s window', () async {
      final report = await transcribe('moonshine', 'moonshine_tiny_5s_i8.tflite', more: ['--trace']);
      final windows = (report['trace'] as List).where((e) => e['stage'] == 'generate').length;
      expect(windows, 3);
    }, skip: missing('moonshine', 'moonshine_tiny_5s_i8.tflite'), timeout: const Timeout(Duration(minutes: 3)));

    test('a wrong transcript fails the run', () async {
      final (code, report) = await run([
        'run', '--model', '.fixtures/moonshine/moonshine_tiny_5s_i8.tflite',
        '--config', 'test/fixtures/moonshine_pipeline.json', '--tokenizer', '.fixtures/moonshine/tokenizer.json',
        '--audio', clip, '--expect-transcript', 'The quick brown fox jumps over the lazy dog', //
      ]);
      expect(code, ExitCode.badOutput);
      expect(((report['findings'] as List).single as Map)['message'], contains('differs from the expected one'));
    }, skip: missing('moonshine', 'moonshine_tiny_5s_i8.tflite'), timeout: const Timeout(Duration(minutes: 3)));

    test('inspect lists the signatures of a multi-signature model', () async {
      final (code, report) = await run(['inspect', '--model', '.fixtures/moonshine/moonshine_tiny_5s_i8.tflite']);
      expect(code, ExitCode.ok);
      final signatures = report['signatures'] as Map;
      expect(signatures.keys, containsAll(['encode', 'decode']));
      final inputs = (signatures['decode'] as Map)['inputs'] as List;
      expect(inputs.map((t) => t['name']), ['args_0', 'args_1', 'args_2']);
      expect(inputs.map((t) => t['dtype']), ['float32', 'int32', 'float32']);
    }, skip: missing('moonshine', 'moonshine_tiny_5s_i8.tflite'));
  });

  test('usage errors', () async {
    final err = StringBuffer();
    expect(await runCli(['run', '--model', 'missing.tflite'], out: StringBuffer(), err: err), ExitCode.usage);
    expect(err.toString(), contains('file not found'));
    expect(await runCli(['frobnicate'], out: StringBuffer(), err: StringBuffer()), ExitCode.usage);
  });

  test('check lists contract problems without needing a model', () async {
    final out = StringBuffer();
    expect(await runCli(['check', '--config', '$assets/mobilenet_objectdetect.yaml'], out: out), ExitCode.ok);
    expect(jsonDecode(out.toString()), {'ok': true, 'problems': []});
  }, skip: File('$assets/mobilenet_objectdetect.yaml').existsSync() ? null : 'bundled configs not found');

  test('labels files: lines, JSON list, id2label and vocab.json', () {
    expect(parseLabels('cat\n dog \n\n'), ['cat', 'dog']);
    expect(parseLabels('["a", "b"]'), ['a', 'b']);
    expect(parseLabels('{"1": "dog", "0": "cat"}'), ['cat', 'dog']);
    expect(parseLabels('{"<pad>": 0, "|": 2, "a": 1}'), ['<pad>', 'a', '|']);
    expect(parseLabels('{"model_type": "vit", "id2label": {"0": "cat", "1": "dog"}}'), ['cat', 'dog']);
  });
}
