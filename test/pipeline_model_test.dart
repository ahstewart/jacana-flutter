import 'package:flutter_test/flutter_test.dart';
import 'package:jacana/core/data_models/pipeline.dart';

/// A config exactly as pipeline_schema.py dumps it (model_dump(mode='json')):
/// optional fields are present with null values.
const backendConfig = {
  'metadata': [
    {
      'schema_version': '1.0.0',
      'model_name': 'ssd',
      'model_version': '1',
      'model_task': 'object_detection',
      'framework': 'tflite',
      'source_repository': null,
    },
  ],
  'inputs': [
    {'name': 'image', 'shape': [1, 300, 300, 3], 'dtype': 'uint8'},
  ],
  'outputs': [
    {'name': 'boxes', 'shape': [1, 10, 4], 'dtype': 'float32'},
  ],
  'preprocessing': [
    {
      'input_name': 'image',
      'expects_type': 'image',
      'steps': [
        {'step': 'resize_image', 'params': {'height': 300, 'width': 300}},
      ],
    },
  ],
  'postprocessing': [
    {
      'output_name': 'detections',
      'interpretation': 'detection_boxes_scores_classes',
      'source_tensors': ['boxes'],
      'coordinate_format': 'normalized_ymin_xmin_ymax_xmax',
      'steps': [
        {'step': 'decode_boxes', 'params': {'box_tensor': 'boxes'}},
        {'step': 'apply_nms', 'params': null},
      ],
    },
  ],
};

void main() {
  test('parses backend-dumped configs with null optional fields', () {
    final p = Pipeline.fromJson(backendConfig);
    expect(p.metadata.single.source_repository, '');
    expect(p.postprocessing.single.coordinate_format,
        'normalized_ymin_xmin_ymax_xmax');
    expect(p.postprocessing.single.steps.last.params, isEmpty);
  });

  test('defaults schema_version and framework when absent', () {
    final p = Pipeline.fromJson({
      ...backendConfig,
      'metadata': [
        {'model_name': 'm', 'model_task': 'image_classification'},
      ],
    });
    expect(p.metadata.single.schema_version, '1.0.0');
    expect(p.metadata.single.framework, 'tflite');
  });
}
