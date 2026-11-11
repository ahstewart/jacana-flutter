import 'contract.g.dart';
import 'errors.dart';

/// A tensor as declared in the pipeline config.
class TensorSpec {
  final String name;
  final List<int> shape;
  final String dtype;

  const TensorSpec(this.name, this.shape, this.dtype);

  factory TensorSpec.fromJson(Map<String, dynamic> json) => TensorSpec(
    json['name'] as String,
    [for (final d in (json['shape'] as List? ?? const [])) (d as num).toInt()],
    (json['dtype'] as String? ?? 'float32').toLowerCase(),
  );
}

/// One pre- or post-processing step and its params.
class StepSpec {
  final String step;
  final Map<String, dynamic> params;

  const StepSpec(this.step, [this.params = const {}]);

  factory StepSpec.fromJson(Map<String, dynamic> json) => StepSpec(
    (json['step'] as String).toLowerCase(),
    _stringKeyed(json['params']),
  );

  String? string(String key) => params[key] as String?;
  int? integer(String key) => (params[key] as num?)?.toInt();
  double? number(String key) => (params[key] as num?)?.toDouble();
  bool? flag(String key) => params[key] as bool?;
}

class PreprocessBlockSpec {
  final String inputName;

  /// image | text | audio
  final String expectsType;
  final List<StepSpec> steps;

  const PreprocessBlockSpec(this.inputName, this.expectsType, this.steps);

  factory PreprocessBlockSpec.fromJson(Map<String, dynamic> json) =>
      PreprocessBlockSpec(
        json['input_name'] as String,
        (json['expects_type'] as String? ?? 'image').toLowerCase(),
        _steps(json['steps']),
      );

  StepSpec? stepNamed(String name) =>
      steps.where((s) => s.step == name).firstOrNull;
}

class PostprocessBlockSpec {
  final String outputName;
  final String interpretation;
  final List<String> sourceTensors;
  final String? coordinateFormat;
  final List<StepSpec> steps;

  const PostprocessBlockSpec(
    this.outputName,
    this.interpretation,
    this.sourceTensors,
    this.coordinateFormat,
    this.steps,
  );

  factory PostprocessBlockSpec.fromJson(Map<String, dynamic> json) {
    final interpretation = (json['interpretation'] as String).toLowerCase();
    return PostprocessBlockSpec(
      json['output_name'] as String,
      _legacyInterpretations[interpretation] ?? interpretation,
      [for (final t in (json['source_tensors'] as List? ?? const [])) t as String],
      json['coordinate_format'] as String?,
      _steps(json['steps']),
    );
  }

  bool get isClassification => interpretation.startsWith('classification_');

  StepSpec? stepNamed(String name) =>
      steps.where((s) => s.step == name).firstOrNull;
}

/// A parsed pipeline config.
///
/// Parsing is tolerant about *form* (YAML-derived maps, missing optional
/// fields, configs stored under schema 1.0.0) but [problems] reports anything
/// the contract does not allow, so callers can refuse to run a bad config.
class PipelineSpec {
  final String schemaVersion;
  final String modelName;
  final String modelTask;
  final String framework;
  final List<TensorSpec> inputs;
  final List<TensorSpec> outputs;
  final List<PreprocessBlockSpec> preprocessing;
  final List<PostprocessBlockSpec> postprocessing;

  const PipelineSpec({
    required this.schemaVersion,
    required this.modelName,
    required this.modelTask,
    required this.framework,
    required this.inputs,
    required this.outputs,
    required this.preprocessing,
    required this.postprocessing,
  });

  factory PipelineSpec.fromJson(Map<String, dynamic> json) {
    final metadata = json['metadata'];
    final meta = _stringKeyed(
      metadata is List ? (metadata.isEmpty ? null : metadata.first) : metadata,
    );
    List<T> list<T>(String key, T Function(Map<String, dynamic>) parse) => [
      for (final item in (json[key] as List? ?? const []))
        parse(_stringKeyed(item)),
    ];
    try {
      return PipelineSpec(
        schemaVersion: '${meta['schema_version'] ?? '1.0.0'}',
        modelName: '${meta['model_name'] ?? ''}',
        modelTask: normalizeTask('${meta['model_task'] ?? ''}'),
        framework: '${meta['framework'] ?? 'tflite'}',
        inputs: list('inputs', TensorSpec.fromJson),
        outputs: list('outputs', TensorSpec.fromJson),
        preprocessing: list('preprocessing', PreprocessBlockSpec.fromJson),
        postprocessing: list('postprocessing', PostprocessBlockSpec.fromJson),
      );
    } on TypeError catch (e) {
      throw PipelineException('config', 'Malformed pipeline config: $e');
    }
  }

  bool get isMediaPipe => framework == 'mediapipe_litert';

  PreprocessBlockSpec? blockForInput(String inputName) =>
      preprocessing.where((b) => b.inputName == inputName).firstOrNull;

  /// The input a caller should supply a value of [expectsType] for.
  String? inputNameForType(String expectsType) =>
      preprocessing.where((b) => b.expectsType == expectsType).firstOrNull?.inputName;

  /// Contract violations that would make the engine fail or misbehave.
  /// Mirrors the error-level rules of `static_check` in pipeline_schema.py.
  List<String> problems() {
    final out = <String>[];
    final inputNames = {for (final t in inputs) t.name};
    final outputNames = {for (final t in outputs) t.name};

    if (!contractTasks.contains(modelTask)) {
      out.add("metadata: unknown model_task '$modelTask'");
    }
    for (final (i, block) in preprocessing.indexed) {
      final at = 'preprocessing[$i]';
      if (!inputNames.contains(block.inputName)) {
        out.add("$at: '${block.inputName}' is not a declared input");
      }
      final allowed = contractPreprocessStepsByInputType[block.expectsType];
      if (allowed == null) {
        out.add("$at: unknown expects_type '${block.expectsType}'");
        continue;
      }
      for (final step in block.steps) {
        if (!contractPreprocessSteps.containsKey(step.step)) {
          out.add("$at: unknown step '${step.step}'");
        } else if (!allowed.contains(step.step)) {
          out.add("$at: step '${step.step}' cannot be used on ${block.expectsType} input");
        }
      }
    }
    if (postprocessing.isEmpty) out.add('postprocessing: no blocks');
    for (final (i, block) in postprocessing.indexed) {
      final at = 'postprocessing[$i]';
      final allowed = contractPostprocessStepsByInterpretation[block.interpretation];
      if (allowed == null) {
        out.add("$at: unknown interpretation '${block.interpretation}'");
        continue;
      }
      if (block.sourceTensors.isEmpty) out.add('$at: no source tensors');
      for (final name in block.sourceTensors) {
        if (!outputNames.contains(name)) {
          out.add("$at: source tensor '$name' is not a declared output");
        }
      }
      for (final step in block.steps) {
        if (!contractPostprocessSteps.containsKey(step.step)) {
          out.add("$at: unknown step '${step.step}'");
        } else if (!allowed.contains(step.step)) {
          out.add("$at: step '${step.step}' cannot be used with interpretation '${block.interpretation}'");
        }
        for (final key in contractTensorRefParams) {
          final ref = step.string(key);
          if (ref != null && !outputNames.contains(ref)) {
            out.add("$at: ${step.step}.$key '$ref' is not a declared output");
          }
        }
      }
      if (block.coordinateFormat != null &&
          !contractCoordinateFormats.contains(block.coordinateFormat)) {
        out.add("$at: unknown coordinate_format '${block.coordinateFormat}'");
      }
    }
    return out;
  }
}

/// Canonical task name: 'image-classification' -> 'image_classification'.
String normalizeTask(String task) {
  final t = task.trim().toLowerCase().replaceAll('-', '_');
  return contractTaskAliases[t] ?? t;
}

// Interpretations written by configs that predate the contract.
const _legacyInterpretations = {'image_segmentation_masks': 'segmentation_mask'};

List<StepSpec> _steps(Object? raw) => [
  for (final step in (raw as List? ?? const [])) StepSpec.fromJson(_stringKeyed(step)),
];

/// Maps decoded from YAML are `Map<dynamic, dynamic>`; normalize the keys.
Map<String, dynamic> _stringKeyed(Object? raw) {
  if (raw == null) return const {};
  if (raw is! Map) {
    throw PipelineException('config', 'Expected a mapping, got ${raw.runtimeType}');
  }
  return {for (final e in raw.entries) '${e.key}': e.value};
}
