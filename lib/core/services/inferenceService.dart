import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:flutter_gemma/flutter_gemma.dart';
import 'package:jacana_pipeline/jacana_pipeline.dart' as jp;
import 'package:jacana_pipeline/worker.dart';
import 'package:yaml/yaml.dart';

import '../data_models/inference_result_model.dart';
import '../data_models/inference_stat.dart';
import '../data_models/pipeline.dart';
import '../services/stats_service.dart';
import 'tflite_runtime.dart';

/// Loads a model with its pipeline config and runs inference on it.
///
/// The pipeline itself (preprocessing, the model call, postprocessing, text
/// generation) is not implemented here: it is the `jacana_pipeline` engine,
/// the same code `jacana-cli` runs to verify configs. This class supplies what
/// is specific to the app: reading assets, the tflite_flutter runtime, the
/// MediaPipe LLM path, and stats.
///
/// TFLite models run in a background isolate, so nothing the pipeline does
/// (image resizing, tokenizing, the model, the generation loop) blocks the UI.
class InferenceService {
  PipelineWorker? _worker;
  InferenceModel? _mediaPipeLlm;
  Pipeline? modelPipeline;
  jp.PipelineSpec? _spec;

  bool get isReady =>
      (_worker != null || _mediaPipeLlm != null) && modelPipeline != null;

  bool get _isMediaPipeLlm =>
      modelPipeline?.metadata.firstOrNull?.framework == 'mediapipe_litert';

  final String modelPath;
  final String pipelinePath;
  // When true, modelPath and pipelinePath are filesystem paths (downloaded models).
  // When false (default), they are Flutter asset paths.
  final bool isLocalFile;
  // Directory containing the downloaded model assets (tflite, labels, etc.).
  // Required when isLocalFile is true.
  final String? localDir;

  // Optional stat recording — set when the model has a known version ID.
  final String? modelVersionId;
  final String? modelDisplayName;
  final StatsService? _statsService;

  InferenceService({
    required this.modelPath,
    required this.pipelinePath,
    this.isLocalFile = false,
    this.localDir,
    this.modelVersionId,
    this.modelDisplayName,
    StatsService? statsService,
  }) : _statsService = statsService;

  // Call this to initialize
  Future<void> initialize() async {
    final pipelineMap = await _readPipeline();
    modelPipeline = Pipeline.fromJson(pipelineMap);
    final spec = jp.PipelineSpec.fromJson(pipelineMap);
    _spec = spec;
    if (_isMediaPipeLlm) {
      await _initializeMediaPipeLlm();
      return;
    }

    final tokenizer = await _readTokenizer(spec);
    _worker = await PipelineWorker.spawn(
      PipelineWorkerSetup(
        config: pipelineMap,
        openRuntime: (isLocalFile
                ? TfliteModelSource.file(modelPath)
                : TfliteModelSource.bytes(
                  (await rootBundle.load(modelPath)).buffer.asUint8List(),
                ))
            .open,
        labels: await _readLabels(spec),
        tokenizerJson: tokenizer.$1,
        vocabTxt: tokenizer.$2,
      ),
    );
    if (kDebugMode) {
      debugPrint('[InferenceService] Model inputs: ${_worker!.inputs}');
      debugPrint('[InferenceService] Model outputs: ${_worker!.outputs}');
    }
  }

  /// Downloaded pipelines are JSON; bundled ones are YAML. Both decode to the
  /// same map.
  Future<Map<String, dynamic>> _readPipeline() async {
    final contents =
        isLocalFile
            ? await File(pipelinePath).readAsString()
            : await rootBundle.loadString(pipelinePath);
    final decoded =
        contents.trimLeft().startsWith('{')
            ? jsonDecode(contents)
            : _yamlToJson(loadYaml(contents));
    return decoded as Map<String, dynamic>;
  }

  static dynamic _yamlToJson(dynamic yaml) {
    if (yaml is YamlMap) {
      return <String, dynamic>{
        for (final e in yaml.entries) e.key.toString(): _yamlToJson(e.value),
      };
    }
    if (yaml is YamlList) return yaml.map(_yamlToJson).toList();
    return yaml;
  }

  /// A downloaded model keeps each asset as a flat file named after its asset
  /// key (`labels`, `tokenizer`, `vocab`); a bundled one names its files in
  /// the pipeline.
  Future<String?> _readAsset(String localName, String? bundledPath) async {
    try {
      if (isLocalFile) {
        if (localDir == null) return null;
        final file = File('$localDir/$localName');
        return await file.exists() ? await file.readAsString() : null;
      }
      return bundledPath == null ? null : await rootBundle.loadString(bundledPath);
    } catch (e) {
      debugPrint('[InferenceService] Could not read $localName: $e');
      return null;
    }
  }

  Future<List<String>?> _readLabels(jp.PipelineSpec spec) async {
    String? bundled;
    for (final block in spec.postprocessing) {
      bundled ??=
          block.stepNamed('map_labels')?.string('labels_url') ??
          block.stepNamed('ctc_decode')?.string('vocabulary_url');
    }
    final content = await _readAsset('labels', bundled);
    return content == null ? null : jp.parseLabels(content);
  }

  /// (tokenizer.json content, vocab.txt content) — at most one is non-null.
  Future<(String?, String?)> _readTokenizer(jp.PipelineSpec spec) async {
    final needsTokenizer =
        spec.preprocessing.any((b) => b.expectsType == 'text') ||
        spec.postprocessing.any((b) => b.stepNamed('decode_tokens') != null);
    if (!needsTokenizer) return (null, null);
    final step =
        spec.preprocessing
            .map((b) => b.stepNamed('tokenize'))
            .nonNulls
            .firstOrNull;
    final tokenizerJson = await _readAsset(
      'tokenizer',
      step?.string('tokenizer_file'),
    );
    if (tokenizerJson != null) return (tokenizerJson, null);
    return (null, await _readAsset('vocab', step?.string('vocab_file')));
  }

  jp.StepSpec? get _mediaPipeStep =>
      _spec?.postprocessing
          .map((b) => b.stepNamed('mediapipe_generate'))
          .nonNulls
          .firstOrNull;

  Future<void> _initializeMediaPipeLlm() async {
    final step = _mediaPipeStep;
    const modelTypes = {
      'gemmaIt': ModelType.gemmaIt,
      'general': ModelType.general,
      'deepSeek': ModelType.deepSeek,
      'qwen': ModelType.qwen,
      'llama': ModelType.llama,
      'hammer': ModelType.hammer,
    };

    await FlutterGemma.initialize();
    await FlutterGemma.installModel(
      modelType: modelTypes[step?.string('model_type')] ?? ModelType.gemmaIt,
      fileType: ModelFileType.task,
    ).fromFile(modelPath).install();
    _mediaPipeLlm = await FlutterGemma.getActiveModel(
      maxTokens: step?.integer('max_tokens') ?? 512,
    );
    debugPrint('[InferenceService] MediaPipe LLM initialized: $modelPath');
  }

  // ── Public entry point (times the run and records stats) ─────────────────

  /// Runs the model. [inferenceInputs] is keyed by pipeline input name; the
  /// value is an `img.Image`, a `String` or WAV bytes, depending on what that
  /// input's preprocessing block expects.
  Future<Map<String, InferenceResult>> performInference(
    Map<String, dynamic> inferenceInputs,
  ) async {
    final sw = Stopwatch()..start();
    Map<String, InferenceResult> results = {};
    bool success = true;
    try {
      results = await _doInference(inferenceInputs);
      success = !results.values.any((r) => r is ErrorResult);
      return results;
    } catch (e) {
      success = false;
      rethrow;
    } finally {
      sw.stop();
      if (modelVersionId != null && _statsService != null) {
        _recordStat(sw.elapsedMilliseconds, success, results);
      }
    }
  }

  void _recordStat(int ms, bool success, Map<String, InferenceResult> results) {
    double? topConfidence;
    int? numResults;
    for (final result in results.values) {
      if (result is ClassificationResult && result.results.isNotEmpty) {
        topConfidence =
            (result.results.first['confidence'] as num?)?.toDouble();
        numResults = result.results.length;
        break;
      } else if (result is DetectionResult) {
        final all = result.results.values.expand((v) => v).toList();
        numResults = all.length;
        if (all.isNotEmpty) {
          final confs = all.map(
            (d) => (d['confidence'] as num? ?? 0).toDouble(),
          );
          topConfidence = confs.reduce((a, b) => a + b) / confs.length;
        }
        break;
      }
    }

    final stat = InferenceStat(
      modelVersionId: modelVersionId!,
      modelName: modelDisplayName ?? '',
      taskType: modelPipeline?.metadata.firstOrNull?.model_task,
      timestamp: DateTime.now(),
      totalInferenceMs: ms,
      success: success,
      topConfidence: topConfidence,
      numResults: numResults,
      deviceModel: DeviceInfoHelper.cachedDeviceModel,
      platform: Platform.isAndroid ? 'android' : 'ios',
    );

    // Fire-and-forget — stat recording must never delay inference results.
    _statsService!.recordStat(stat).catchError((_) {});
  }

  // ── Internal inference implementation ────────────────────────────────────

  Future<Map<String, InferenceResult>> _doInference(
    Map<String, dynamic> inferenceInputs,
  ) async {
    if (_isMediaPipeLlm) {
      return _runMediaPipeLlmInference(inferenceInputs);
    }
    final worker = _worker;
    final spec = _spec;
    if (worker == null || spec == null) {
      throw StateError('InferenceService.initialize() has not completed.');
    }
    // The feature screens hand the same value to every declared input. Only
    // inputs with a preprocessing block take a raw value; the engine derives
    // the rest (attention mask, token types) itself.
    final inputs = <String, Object?>{
      for (final entry in inferenceInputs.entries)
        if (entry.value is jp.Tensor || spec.blockForInput(entry.key) != null)
          entry.key: entry.value,
    };
    final outputs = await worker.run(inputs);
    return {
      for (final entry in outputs.entries) entry.key: _toResult(entry.value),
    };
  }

  /// Maps the engine's typed outputs onto the result classes the screens use.
  static InferenceResult _toResult(jp.PipelineOutput output) => switch (output) {
    jp.ClassificationOutput o => ClassificationResult([
      for (final c in o.classes) c.toMap(),
    ]),
    jp.DetectionOutput o => DetectionResult({
      0: [for (final d in o.detections) d.toMap()],
    }),
    jp.SegmentationOutput o => SegmentationResult(
      mask: o.toImage(),
      numClasses: o.numClasses,
      palette: o.palette,
      labels: o.labels,
    ),
    jp.TextOutput o =>
      o.interpretation == 'speech_recognition'
          ? SpeechResult(o.text)
          : TextResult(o.text),
    jp.ImageOutput o => GeneratedImageResult(o.image),
  };

  /// Stops a text generation that is in progress; the pending
  /// [performInference] call completes with the text generated so far.
  void cancelGeneration() => _worker?.cancelGeneration();

  Future<Map<String, InferenceResult>> _runMediaPipeLlmInference(
    Map<String, dynamic> inputs,
  ) async {
    final prompt = inputs.values.first.toString();
    final step = _mediaPipeStep;

    final session = await _mediaPipeLlm!.createSession(
      temperature: step?.number('temperature') ?? 0.8,
      topK: step?.integer('top_k') ?? 40,
      randomSeed: step?.integer('random_seed') ?? 0,
    );
    await session.addQueryChunk(Message.text(text: prompt, isUser: true));
    final response = await session.getResponse();
    await session.close();
    return {'generated_text': TextResult(response)};
  }

  // method to dispose of the inference objects from memory
  void dispose() {
    unawaited(_mediaPipeLlm?.close());
    _mediaPipeLlm = null;
    unawaited(_worker?.close());
    _worker = null;
    modelPipeline = null;
    _spec = null;
    if (kDebugMode) {
      debugPrint("Inference Object disposed.");
    }
  }
}
