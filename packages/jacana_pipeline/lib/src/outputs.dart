import 'dart:typed_data';

import 'package:image/image.dart' as img;

import 'classification.dart';
import 'detection.dart';

/// The typed result of one postprocessing block.
sealed class PipelineOutput {
  const PipelineOutput();

  /// The contract interpretation that produced this result.
  String get interpretation;

  /// A JSON-safe summary (used by jacana-cli and by verification).
  Map<String, dynamic> toJson();
}

class ClassificationOutput extends PipelineOutput {
  @override
  final String interpretation;

  /// Best first.
  final List<Classification> classes;

  /// Number of classes the model scored.
  final int numClasses;

  /// Sum of all class scores (≈ 1 when they are probabilities).
  final double scoreSum;

  const ClassificationOutput(
    this.interpretation,
    this.classes, {
    required this.numClasses,
    required this.scoreSum,
  });

  @override
  Map<String, dynamic> toJson() => {
    'type': 'classification',
    'num_classes': numClasses,
    'score_sum': scoreSum,
    'classes': [for (final c in classes) c.toMap()],
  };
}

class DetectionOutput extends PipelineOutput {
  /// Best first; boxes normalized to [0, 1].
  final List<Detection> detections;

  const DetectionOutput(this.detections);

  @override
  String get interpretation => 'detection_boxes_scores_classes';

  @override
  Map<String, dynamic> toJson() => {
    'type': 'detection',
    'detections': [for (final d in detections) d.toMap()],
  };
}

class SegmentationOutput extends PipelineOutput {
  final int height;
  final int width;

  /// Row-major class index per pixel.
  final Int32List classes;
  final int numClasses;

  /// RGB per class index.
  final List<List<int>> palette;
  final List<String>? labels;

  const SegmentationOutput({
    required this.height,
    required this.width,
    required this.classes,
    required this.numClasses,
    required this.palette,
    this.labels,
  });

  @override
  String get interpretation => 'segmentation_mask';

  /// The mask colorized with [palette].
  img.Image toImage() {
    final image = img.Image(width: width, height: height);
    for (var y = 0; y < height; y++) {
      for (var x = 0; x < width; x++) {
        final rgb = palette[classes[y * width + x].clamp(0, palette.length - 1)];
        image.setPixelRgb(x, y, rgb[0], rgb[1], rgb[2]);
      }
    }
    return image;
  }

  /// Pixel count per class index that occurs in the mask.
  Map<int, int> histogram() {
    final counts = <int, int>{};
    for (final c in classes) {
      counts[c] = (counts[c] ?? 0) + 1;
    }
    return counts;
  }

  @override
  Map<String, dynamic> toJson() {
    final counts = histogram().entries.toList()
      ..sort((a, b) => b.value.compareTo(a.value));
    return {
      'type': 'segmentation',
      'height': height,
      'width': width,
      'num_classes': numClasses,
      'class_pixels': {
        for (final e in counts)
          (labels != null && e.key < labels!.length ? labels![e.key] : '${e.key}'): e.value,
      },
    };
  }
}

class TextOutput extends PipelineOutput {
  /// text_generation | image_to_text | speech_recognition
  @override
  final String interpretation;
  final String text;

  /// Token IDs the text was decoded from, when there are any.
  final List<int>? tokenIds;

  const TextOutput(this.interpretation, this.text, {this.tokenIds});

  @override
  Map<String, dynamic> toJson() => {
    'type': 'text',
    'text': text,
    if (tokenIds != null) 'num_tokens': tokenIds!.length,
  };
}

class ImageOutput extends PipelineOutput {
  final img.Image image;

  const ImageOutput(this.image);

  @override
  String get interpretation => 'generated_image';

  @override
  Map<String, dynamic> toJson() => {
    'type': 'image',
    'height': image.height,
    'width': image.width,
  };
}
