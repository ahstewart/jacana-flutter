import 'outputs.dart';

/// A sanity-check result for a pipeline output.
class Finding {
  /// 'error': the output cannot be right. 'warning': suspicious, may be legitimate.
  final String severity;
  final String message;

  const Finding(this.severity, this.message);

  bool get isError => severity == 'error';

  Map<String, dynamic> toJson() => {'severity': severity, 'message': message};

  @override
  String toString() => '$severity: $message';
}

/// Checks that hold for any correct output of this kind, whatever the input
/// was (verification level L2). They catch pipelines that run without
/// crashing but produce garbage: NaN scores, a softmax applied twice, boxes
/// with no area, text stuck in a loop.
List<Finding> checkInvariants(PipelineOutput output) {
  final findings = <Finding>[];
  void error(String m) => findings.add(Finding('error', m));
  void warning(String m) => findings.add(Finding('warning', m));

  switch (output) {
    case ClassificationOutput o:
      if (o.classes.isEmpty) {
        error('No classes returned');
        break;
      }
      final scores = [for (final c in o.classes) c.score];
      if (scores.any((s) => s.isNaN || s.isInfinite)) {
        error('Scores contain NaN or infinity');
        break;
      }
      if (o.interpretation != 'classification_scores' || o.scoreSum.isFinite && (o.scoreSum - 1).abs() < 0.02) {
        if (scores.first < 0 || scores.first > 1.0001) {
          error('Top score ${scores.first} is not a probability');
        }
        if ((o.scoreSum - 1).abs() > 0.02) {
          warning('Scores sum to ${o.scoreSum.toStringAsFixed(4)}, not 1 (expected unless the model is multi-label)');
        }
      }
      if (o.numClasses > 1 && scores.length > 1 && scores.first - scores.last < 1e-6) {
        error('All top scores are identical (${scores.first}): the model is not discriminating');
      } else if (o.numClasses > 10 && scores.first < 3.0 / o.numClasses) {
        // softmax(softmax(x)) can never exceed e / N.
        warning('Top score ${scores.first} is close to uniform (1/${o.numClasses}); a softmax may have been applied twice');
      }
    case DetectionOutput o:
      for (final d in o.detections) {
        if (d.score.isNaN || d.score < 0 || d.score > 1.0001) {
          error("Detection '${d.label}' has score ${d.score}, which is not a probability");
          break;
        }
      }
      final degenerate = o.detections.where((d) => d.ymax <= d.ymin || d.xmax <= d.xmin).length;
      if (degenerate > 0) {
        error('$degenerate of ${o.detections.length} boxes have no area: coordinate_format is probably wrong');
      }
      final fullFrame = o.detections.where((d) => d.area > 0.98).length;
      if (o.detections.length > 1 && fullFrame == o.detections.length) {
        warning('Every box covers the whole image: boxes may be in pixels, not normalized');
      }
    case SegmentationOutput o:
      final histogram = o.histogram();
      if (histogram.keys.any((c) => c < 0 || c >= o.numClasses)) {
        error('Mask contains class indices outside 0..${o.numClasses - 1}');
      }
      if (histogram.length == 1) {
        warning('The whole mask is a single class (${histogram.keys.first})');
      }
    case TextOutput o:
      if (o.text.trim().isEmpty) {
        error('Empty text');
        break;
      }
      final replacement = '�'.allMatches(o.text).length;
      if (replacement > o.text.length * 0.1) {
        error('Text is mostly undecodable characters: tokenizer and model do not match');
      }
      final ids = o.tokenIds;
      if (ids != null && ids.length >= 16) {
        var longestRun = 1, run = 1;
        for (var i = 1; i < ids.length; i++) {
          run = ids[i] == ids[i - 1] ? run + 1 : 1;
          if (run > longestRun) longestRun = run;
        }
        if (longestRun >= 8 || ids.toSet().length < ids.length * 0.2) {
          warning('Output repeats itself (${ids.toSet().length} distinct tokens in ${ids.length})');
        }
      }
    case ImageOutput o:
      final first = o.image.getPixel(0, 0);
      var uniform = true;
      for (final p in o.image) {
        if (p.r != first.r || p.g != first.g || p.b != first.b) {
          uniform = false;
          break;
        }
      }
      if (uniform) error('Every pixel has the same color: value_range is probably wrong');
  }
  return findings;
}
