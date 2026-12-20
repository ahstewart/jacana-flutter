import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;

import 'package:args/args.dart';
import 'package:image/image.dart' as img;
import 'package:jacana_pipeline/jacana_pipeline.dart';
import 'package:path/path.dart' as p;

import 'assets.dart';
import 'litert_locator.dart';
import 'litert_runtime.dart';

/// Process exit codes.
abstract final class ExitCode {
  /// The pipeline ran and its output passed every check.
  static const ok = 0;

  /// The pipeline could not run (bad config, model failed to load, step error).
  static const failed = 1;

  /// The command line was wrong.
  static const usage = 2;

  /// The pipeline ran, but its output failed a sanity check or an expectation.
  static const badOutput = 3;
}

const _usage = '''
jacana — run a Jacana pipeline headlessly, with the engine the app uses.

Usage:
  jacana run     --model <file.tflite> --config <pipeline.json|yaml> [input] [options]
  jacana inspect --model <file.tflite>
  jacana check   --config <pipeline.json|yaml>

Exit codes: 0 ok · 1 pipeline failed · 2 usage error · 3 ran, but the output failed a check
''';

ArgParser _runParser() => ArgParser()
  ..addOption('model', help: 'The .tflite model file.')
  ..addOption('config', help: 'The pipeline config (JSON or YAML).')
  ..addOption('assets', help: 'Folder in the app download layout (tflite, pipeline_spec.json, labels, tokenizer, vocab).')
  ..addOption('image', help: 'Image file for the image input.')
  ..addOption('text', help: 'Text for the text input.')
  ..addOption('audio', help: 'WAV file for the audio input.')
  ..addOption('labels', help: 'Labels file (one per line, or JSON).')
  ..addOption('tokenizer', help: 'tokenizer.json file.')
  ..addOption('vocab', help: 'vocab.txt (WordPiece) or CTC vocabulary file.')
  ..addOption('expect-label', help: 'Fail unless a returned class / detection label contains this text.')
  ..addOption('expect-box',
      help: 'Fail unless a detection (matching --expect-label, if given) overlaps this box: '
          'ymin,xmin,ymax,xmax in 0-1, IoU >= 0.5.')
  ..addOption('expect-text', help: 'Fail unless the text output contains this text.')
  ..addOption('expect-transcript',
      help: 'Fail unless the text output says this, give or take a quarter of the words '
          '(case and punctuation ignored).')
  ..addOption('save', help: 'Write an image / mask output to this PNG file.')
  ..addOption('seed', help: 'Random seed for sampling.', defaultsTo: '0')
  ..addOption('threads', defaultsTo: '4')
  ..addOption('litert-lib', help: 'Path to the LiteRT shared library.')
  ..addFlag('json', help: 'Print one JSON document and nothing else.', negatable: false)
  ..addFlag('trace', help: 'Include the per-stage tensor trace.', negatable: false);

/// Runs the CLI and returns the exit code.
Future<int> runCli(List<String> args, {StringSink? out, StringSink? err}) async {
  out ??= stdout;
  err ??= stderr;
  if (args.isEmpty || args.first == 'help' || args.first == '--help' || args.first == '-h') {
    out.writeln(_usage);
    out.writeln(_runParser().usage);
    return args.isEmpty ? ExitCode.usage : ExitCode.ok;
  }
  final ArgResults options;
  try {
    options = _runParser().parse(args.skip(1));
  } on FormatException catch (e) {
    err.writeln('${e.message}\n\n$_usage');
    return ExitCode.usage;
  }
  try {
    return switch (args.first) {
      'run' => await _run(options, out, err),
      'inspect' => _inspect(options, out, err),
      'check' => _check(options, out, err),
      _ => _usageError(err, "Unknown command '${args.first}'"),
    };
  } on _UsageException catch (e) {
    return _usageError(err, e.message);
  }
}

class _UsageException implements Exception {
  final String message;

  _UsageException(this.message);
}

int _usageError(StringSink err, String message) {
  err.writeln('$message\n\n$_usage');
  return ExitCode.usage;
}

String _required(ArgResults options, String name, {String? fallback}) {
  final value = options[name] as String? ?? fallback;
  if (value == null) throw _UsageException('--$name is required');
  if (!File(value).existsSync()) throw _UsageException('--$name: file not found: $value');
  return value;
}

String? _inAssets(ArgResults options, String name) {
  final dir = options['assets'] as String?;
  if (dir == null) return null;
  final path = p.join(dir, name);
  return File(path).existsSync() ? path : null;
}

String _json(Object? value) => const JsonEncoder.withIndent('  ').convert(value);

LiteRtRuntime _openRuntime(ArgResults options, String model) {
  final locator = LiteRtLocator();
  final library = locator.locate(explicit: options['litert-lib'] as String?);
  if (library == null) throw LiteRtException(locator.describeFailure());
  return LiteRtRuntime.open(
    model,
    libraryPath: library,
    threads: int.tryParse(options['threads'] as String) ?? 4,
  );
}

int _inspect(ArgResults options, StringSink out, StringSink err) {
  final model = _required(options, 'model', fallback: _inAssets(options, 'tflite'));
  final LiteRtRuntime runtime;
  try {
    runtime = _openRuntime(options, model);
  } on LiteRtException catch (e) {
    out.writeln(_json({'ok': false, 'error': {'stage': 'load', 'message': e.message}}));
    return ExitCode.failed;
  }
  out.writeln(_json({
    'ok': true,
    'litert_version': runtime.version,
    'xnnpack': runtime.accelerated,
    'inputs': [for (final t in runtime.inputs) t.toJson()],
    'outputs': [for (final t in runtime.outputs) t.toJson()],
    // Named entry points. The inputs / outputs above are the default one.
    if (runtime.signatureKeys.length > 1)
      'signatures': {
        for (final key in runtime.signatureKeys)
          key: {
            'inputs': [for (final t in runtime.signature(key).inputs) t.toJson()],
            'outputs': [for (final t in runtime.signature(key).outputs) t.toJson()],
          },
      },
  }));
  runtime.close();
  return ExitCode.ok;
}

int _check(ArgResults options, StringSink out, StringSink err) {
  final config = _required(options, 'config', fallback: _inAssets(options, 'pipeline_spec.json'));
  final List<String> problems;
  try {
    problems = PipelineSpec.fromJson(readConfig(config)).problems();
  } on Object catch (e) {
    out.writeln(_json({'ok': false, 'problems': ['$e']}));
    return ExitCode.failed;
  }
  out.writeln(_json({'ok': problems.isEmpty, 'problems': problems}));
  return problems.isEmpty ? ExitCode.ok : ExitCode.failed;
}

Future<int> _run(ArgResults options, StringSink out, StringSink err) async {
  final modelPath = _required(options, 'model', fallback: _inAssets(options, 'tflite'));
  final configPath = _required(options, 'config', fallback: _inAssets(options, 'pipeline_spec.json'));
  final asJson = options['json'] as bool;
  final trace = PipelineTrace();
  final report = <String, dynamic>{'ok': false};
  final timing = <String, int>{};
  LiteRtRuntime? runtime;

  int finish(int code) {
    runtime?.close();
    if (timing.isNotEmpty) report['timing_ms'] = timing;
    if (options['trace'] as bool) report['trace'] = trace.events;
    if (asJson) {
      out.writeln(_json(report));
    } else {
      _printHuman(report, out);
    }
    return code;
  }

  int fail(String stage, String message) {
    report['error'] = {'stage': stage, 'message': message};
    return finish(ExitCode.failed);
  }

  final PipelineSpec spec;
  try {
    spec = PipelineSpec.fromJson(readConfig(configPath));
  } on Object catch (e) {
    return fail('config', '$e');
  }

  final clock = Stopwatch()..start();
  try {
    runtime = _openRuntime(options, modelPath);
  } on LiteRtException catch (e) {
    return fail('load', e.message);
  } on ArgumentError catch (e) {
    return fail('load', 'Could not load the LiteRT library: $e');
  }
  timing['load'] = clock.elapsedMilliseconds;
  report['runtime'] = {'litert_version': runtime.version, 'xnnpack': runtime.accelerated};
  report['model'] = {
    'inputs': [for (final t in runtime.inputs) t.toJson()],
    'outputs': [for (final t in runtime.outputs) t.toJson()],
  };

  final Map<String, PipelineOutput> results;
  try {
    final loader = AssetLoader(configPath: configPath, assetsDir: options['assets'] as String?);
    final assets = PipelineAssets(
      labels: loader.loadLabels(spec, explicit: options['labels'] as String?),
      tokenizer: loader.loadTokenizer(
        spec,
        tokenizerJson: options['tokenizer'] as String?,
        vocabTxt: options['vocab'] as String?,
      ),
      vocabulary: loader.loadVocabulary(spec, explicit: options['vocab'] as String?),
    );
    report['assets'] = loader.notes;

    final engine = PipelineEngine(
      spec: spec,
      runtime: runtime,
      assets: assets,
      trace: trace,
      random: math.Random(int.tryParse(options['seed'] as String) ?? 0),
    );
    final inputs = _readInputs(options, spec);
    clock.reset();
    results = await engine.run(inputs);
    timing['run'] = clock.elapsedMilliseconds;
  } on _UsageException {
    runtime.close();
    rethrow;
  } on PipelineException catch (e) {
    return fail(e.step, e.message);
  } on LiteRtException catch (e) {
    return fail('model', e.message);
  } on Object catch (e, stack) {
    // Anything else is a bug in the engine, not in the config: keep the stack.
    return fail('engine', '$e\n$stack');
  }

  report['results'] = {for (final e in results.entries) e.key: e.value.toJson()};
  final findings = <Map<String, dynamic>>[
    for (final e in results.entries)
      for (final f in checkInvariants(e.value)) {'output': e.key, ...f.toJson()},
    ..._expectations(options, results),
  ];
  report['findings'] = findings;

  final save = options['save'] as String?;
  if (save != null) {
    final image = results.values
        .map((r) => switch (r) {
              ImageOutput o => o.image,
              SegmentationOutput o => o.toImage(),
              _ => null,
            })
        .nonNulls
        .firstOrNull;
    if (image == null) {
      findings.add({'output': '', 'severity': 'warning', 'message': '--save: no image output to write'});
    } else {
      File(save).writeAsBytesSync(img.encodePng(image));
      report['saved'] = save;
    }
  }

  final bad = findings.any((f) => f['severity'] == 'error');
  report['ok'] = !bad;
  return finish(bad ? ExitCode.badOutput : ExitCode.ok);
}

Map<String, Object?> _readInputs(ArgResults options, PipelineSpec spec) {
  final inputs = <String, Object?>{};
  void add(String option, String type, Object? Function(String) read) {
    final value = options[option] as String?;
    if (value == null) return;
    final name = spec.inputNameForType(type);
    if (name == null) {
      throw _UsageException('--$option was given but the pipeline has no $type input');
    }
    inputs[name] = read(value);
  }

  File existing(String path) =>
      File(path).existsSync() ? File(path) : throw _UsageException('File not found: $path');
  add('image', 'image', (path) {
    final image = img.decodeImage(existing(path).readAsBytesSync());
    if (image == null) throw _UsageException('Not a decodable image: $path');
    // Apply EXIF rotation, as the app does for camera photos.
    return img.bakeOrientation(image);
  });
  add('text', 'text', (text) => text);
  add('audio', 'audio', (path) => existing(path).readAsBytesSync());
  if (inputs.isEmpty) {
    throw _UsageException('Give the pipeline an input: --image, --text or --audio');
  }
  return inputs;
}

/// Golden-answer checks (verification level L3).
List<Map<String, dynamic>> _expectations(ArgResults options, Map<String, PipelineOutput> results) {
  final findings = <Map<String, dynamic>>[];
  bool contains(String haystack, String needle) =>
      haystack.toLowerCase().contains(needle.toLowerCase());

  final label = options['expect-label'] as String?;
  if (label != null) {
    final labels = [
      for (final r in results.values)
        ...switch (r) {
          ClassificationOutput o => o.classes.map((c) => c.label),
          DetectionOutput o => o.detections.map((d) => d.label),
          SegmentationOutput o => o.histogram().keys.map(
            (c) => o.labels != null && c < o.labels!.length ? o.labels![c] : '$c',
          ),
          _ => const <String>[],
        },
    ];
    if (!labels.any((l) => contains(l, label))) {
      findings.add({
        'output': '',
        'severity': 'error',
        'message': "Expected a label containing '$label'; got ${labels.take(10).toList()}",
      });
    }
  }
  final box = options['expect-box'] as String?;
  if (box != null) {
    final parts = [for (final part in box.split(',')) double.tryParse(part.trim())];
    if (parts.length != 4 || parts.contains(null)) {
      throw _UsageException('--expect-box takes ymin,xmin,ymax,xmax');
    }
    final expected = Detection(
      index: -1, classIndex: -1, label: '', score: 1,
      ymin: parts[0]!, xmin: parts[1]!, ymax: parts[2]!, xmax: parts[3]!, //
    );
    final candidates = [
      for (final r in results.values)
        if (r is DetectionOutput)
          ...r.detections.where((d) => label == null || contains(d.label, label)),
    ];
    final best = candidates.fold(0.0, (double best, d) => math.max(best, iou(d, expected)));
    if (best < 0.5) {
      findings.add({
        'output': '',
        'severity': 'error',
        'message': 'Expected a box near [$box]; the closest of ${candidates.length} overlaps it by only '
            '${(best * 100).round()}% — coordinate_format or the box/score tensor roles are probably wrong',
      });
    }
  }
  final text = options['expect-text'] as String?;
  if (text != null) {
    final texts = [for (final r in results.values) if (r is TextOutput) r.text];
    if (!texts.any((t) => contains(t, text))) {
      findings.add({
        'output': '',
        'severity': 'error',
        'message': "Expected text containing '$text'; got $texts",
      });
    }
  }
  final transcript = options['expect-transcript'] as String?;
  if (transcript != null) {
    final texts = [for (final r in results.values) if (r is TextOutput) r.text];
    final best = texts.fold(double.infinity, (double best, t) => math.min(best, wordErrorRate(transcript, t)));
    if (best > 0.25) {
      findings.add({
        'output': '',
        'severity': 'error',
        'message': texts.isEmpty
            ? 'Expected a transcript; the pipeline produced no text'
            : 'The transcript differs from the expected one in ${(best * 100).round()}% of its words: '
                'expected "$transcript", got $texts',
      });
    }
  }
  return findings;
}

void _printHuman(Map<String, dynamic> report, StringSink out) {
  final error = report['error'] as Map?;
  if (error != null) {
    out.writeln('FAILED at ${error['stage']}: ${error['message']}');
  }
  final model = report['model'] as Map?;
  if (model != null) {
    out.writeln('model inputs:  ${(model['inputs'] as List).map(_tensorLine).join(', ')}');
    out.writeln('model outputs: ${(model['outputs'] as List).map(_tensorLine).join(', ')}');
  }
  for (final note in (report['assets'] as List? ?? const [])) {
    out.writeln('asset $note');
  }
  final results = report['results'] as Map<String, dynamic>? ?? const {};
  for (final entry in results.entries) {
    final result = entry.value as Map<String, dynamic>;
    out.writeln('\n${entry.key} (${result['type']}):');
    switch (result['type']) {
      case 'classification':
        for (final c in result['classes'] as List) {
          out.writeln('  ${((c['confidence'] as num) * 100).toStringAsFixed(2).padLeft(6)}%  ${c['label']}');
        }
      case 'detection':
        final detections = result['detections'] as List;
        if (detections.isEmpty) out.writeln('  (no detections above the threshold)');
        for (final d in detections) {
          final box = (d['raw_box'] as List).map((v) => (v as num).toStringAsFixed(3)).join(', ');
          out.writeln('  ${((d['score'] as num) * 100).toStringAsFixed(1).padLeft(5)}%  ${d['label']}  [$box]');
        }
      case 'text':
        out.writeln('  ${result['text']}');
      default:
        out.writeln('  ${jsonEncode(result)}');
    }
  }
  for (final finding in (report['findings'] as List? ?? const [])) {
    out.writeln('\n${(finding['severity'] as String).toUpperCase()}: ${finding['message']}');
  }
  final timing = report['timing_ms'] as Map?;
  if (timing != null) out.writeln('\ntiming: $timing ms');
  final trace = report['trace'] as List?;
  if (trace != null) {
    out.writeln('\ntrace:');
    for (final event in trace) {
      out.writeln('  ${jsonEncode(event)}');
    }
  }
  if (report['ok'] == true) out.writeln('\nOK');
}

String _tensorLine(Object? tensor) {
  final t = tensor as Map;
  return '${t['name']} ${t['dtype']}${t['shape']}';
}
