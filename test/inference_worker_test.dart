import 'package:flutter_test/flutter_test.dart';
import 'package:jacana/core/services/tflite_runtime.dart';
import 'package:jacana_pipeline/jacana_pipeline.dart' as jp;
import 'package:jacana_pipeline/worker.dart';

void main() {
  // The model is opened inside the worker isolate, so the model source has to
  // survive being sent there. An unsendable one fails with "Illegal argument
  // in isolate message" instead of a load error.
  test('the model source can be handed to the pipeline worker isolate', () async {
    final setup = PipelineWorkerSetup(
      config: const {
        'metadata': [
          {'model_name': 'm', 'model_task': 'image_classification'},
        ],
        'inputs': [
          {'name': 'image', 'shape': [1, 2, 2, 3], 'dtype': 'uint8'},
        ],
        'outputs': [
          {'name': 'scores', 'shape': [1, 3], 'dtype': 'float32'},
        ],
        'preprocessing': [
          {'input_name': 'image', 'expects_type': 'image', 'steps': []},
        ],
        'postprocessing': [
          {
            'output_name': 'result',
            'interpretation': 'classification_logits',
            'source_tensors': ['scores'],
            'steps': [],
          },
        ],
      },
      openRuntime: const TfliteModelSource.file('no-such-model.tflite').open,
    );
    Object? error;
    try {
      final worker = await PipelineWorker.spawn(setup);
      await worker.close();
    } catch (e) {
      error = e;
    }
    // No model file (and, on a desktop test host, no TFLite library): opening
    // must fail — but as a load error reported from inside the worker.
    expect(error, isNotNull);
    expect(error, isNot(isA<jp.PipelineException>()));
    expect('$error', isNot(contains('Illegal argument')));
  });
}
