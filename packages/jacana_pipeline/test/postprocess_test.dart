import 'dart:typed_data';

import 'package:jacana_pipeline/jacana_pipeline.dart';
import 'package:test/test.dart';

Float32List f(List<num> v) => Float32List.fromList([for (final x in v) x.toDouble()]);

void main() {
  group('Tensor', () {
    test('dequantizes uint8 outputs', () {
      final t = Tensor([1, 3], DType.uint8, Uint8List.fromList([0, 128, 255]),
          quant: const QuantParams(1 / 255, 0));
      expect(t.toFloat32(), [closeTo(0, 1e-6), closeTo(128 / 255, 1e-6), closeTo(1, 1e-6)]);
    });

    test('round-trips nested lists', () {
      final t = Tensor.fromNested([[[1, 2], [3, 4]]], DType.int32);
      expect(t.shape, [1, 2, 2]);
      expect(t.toNested(), [[[1, 2], [3, 4]]]);
    });

    test('rejects shape/data mismatch', () {
      expect(() => Tensor([2, 2], DType.float32, Float32List(3)), throwsArgumentError);
    });
  });

  group('activations', () {
    test('softmax sums to 1 and is order-preserving', () {
      final p = softmax(f([1, 2, 3]));
      expect(p.reduce((a, b) => a + b), closeTo(1, 1e-6));
      expect(p[2] > p[1] && p[1] > p[0], isTrue);
    });

    test('sigmoid and relu are implemented (previously silently ignored)', () {
      expect(applyActivation('sigmoid', f([0]))[0], closeTo(0.5, 1e-6));
      expect(applyActivation('relu', f([-1, 2])), [0, 2]);
    });

    test('unknown activation fails fast', () {
      expect(() => applyActivation('swish', f([1])), throwsA(isA<PipelineException>()));
    });

    test('detects probabilities', () {
      expect(looksLikeProbabilities(f([0.2, 0.8])), isTrue);
      expect(looksLikeProbabilities(f([2.0, -1.0])), isFalse);
    });
  });

  group('topK / labels', () {
    final labels = ['cat', 'dog', 'fish'];

    test('sorted best first with labels', () {
      final r = topK(f([0.1, 0.7, 0.2]), labels: labels, k: 2);
      expect(r.map((c) => c.label), ['dog', 'fish']);
    });

    test('auto-detects a background class (N+1 outputs, N labels)', () {
      final r = topK(f([0.0, 0.1, 0.9, 0.0]), labels: labels, k: 1);
      expect(r.single.label, 'dog');
      expect(r.single.index, 2);
    });

    test('never throws on missing labels (previously RangeError)', () {
      final r = topK(f([0.1, 0.2, 0.3, 0.4, 0.5]), labels: labels, labelOffset: 0, k: 1);
      expect(r.single.label, 'class 4');
    });
  });

  group('detection', () {
    // Two overlapping "dog" boxes, one "cat" box, one below threshold.
    final boxes = f([
      0.1, 0.1, 0.5, 0.5, //
      0.12, 0.12, 0.52, 0.52,
      0.6, 0.6, 0.9, 0.9,
      0.0, 0.0, 0.1, 0.1,
    ]);
    final scores = f([0.9, 0.8, 0.7, 0.2]);
    final classes = f([1, 1, 0, 0]);
    final labels = ['cat', 'dog'];

    test('works without a num_detections tensor (previously crashed)', () {
      final d = decodeDetections(boxes: boxes, scores: scores, classes: classes, labels: labels, labelOffset: 0);
      expect(d.length, 3);
      expect(d.first.label, 'dog');
      expect(d.first.toMap()['raw_box'], [closeTo(0.1, 1e-6), closeTo(0.1, 1e-6), closeTo(0.5, 1e-6), closeTo(0.5, 1e-6)]);
    });

    test('respects count', () {
      expect(decodeDetections(boxes: boxes, scores: scores, classes: classes, count: 1).length, 1);
    });

    test('NMS removes the overlapping duplicate only', () {
      final d = nonMaxSuppression(
        decodeDetections(boxes: boxes, scores: scores, classes: classes, labels: labels, labelOffset: 0),
        iouThreshold: 0.5,
      );
      expect(d.map((x) => x.label), ['dog', 'cat']);
    });

    test('per-class score matrix takes the argmax', () {
      final d = decodeDetections(
        boxes: f([0, 0, 1, 1]),
        scores: f([0.1, 0.05, 0.85]),
        numClasses: 3,
        labels: ['a', 'b', 'c'],
        labelOffset: 0,
      );
      expect(d.single.label, 'c');
    });

    test('pixel cx_cy_w_h boxes are normalized', () {
      final d = decodeDetections(
        boxes: f([50, 50, 20, 40]),
        scores: f([0.9]),
        coordinateFormat: 'pixel_cx_cy_w_h',
        inputWidth: 100,
        inputHeight: 100,
      );
      final b = d.single;
      expect([b.ymin, b.xmin, b.ymax, b.xmax], [closeTo(0.3, 1e-6), closeTo(0.4, 1e-6), closeTo(0.7, 1e-6), closeTo(0.6, 1e-6)]);
    });
  });

  group('fused detection tensors', () {
    // Two boxes, three classes.
    final rows = [
      [0.5, 0.5, 0.2, 0.4, 0.1, 0.9, 0.2],
      [0.3, 0.3, 0.1, 0.1, 0.7, 0.1, 0.1],
    ];

    test('boxes_scores, rows last ([1, N, 4+C])', () {
      final fused = splitFusedDetections(Tensor([1, 2, 7], DType.float32, f(rows.expand((r) => r).toList())), 'boxes_scores');
      expect(fused.numClasses, 3);
      expect(fused.boxes, f([0.5, 0.5, 0.2, 0.4, 0.3, 0.3, 0.1, 0.1]));
      expect(fused.scores, f([0.1, 0.9, 0.2, 0.7, 0.1, 0.1]));
    });

    test('boxes_scores, rows along the middle axis ([1, 4+C, N]) as Ultralytics exports', () {
      final channelsFirst = [for (var c = 0; c < 7; c++) for (final r in rows) r[c]];
      final fused = splitFusedDetections(Tensor([1, 7, 2], DType.float32, f(channelsFirst)), 'boxes_scores');
      expect(fused.boxes, f([0.5, 0.5, 0.2, 0.4, 0.3, 0.3, 0.1, 0.1]));
      final d = decodeDetections(
        boxes: fused.boxes, scores: fused.scores, numClasses: fused.numClasses,
        coordinateFormat: 'normalized_cx_cy_w_h', labels: ['a', 'b', 'c'], labelOffset: 0,
      );
      expect(d.map((x) => x.label), ['b', 'a']);
    });

    test('boxes_objectness_scores multiplies class scores by objectness', () {
      final fused = splitFusedDetections(
        Tensor([1, 1, 7], DType.float32, f([0, 0, 1, 1, 0.5, 0.8, 0.2])),
        'boxes_objectness_scores',
      );
      expect(fused.numClasses, 2);
      expect(fused.scores, [closeTo(0.4, 1e-6), closeTo(0.1, 1e-6)]);
    });

    test('boxes_score_class ([1, N, 6], NMS already applied)', () {
      final fused = splitFusedDetections(
        Tensor([1, 2, 6], DType.float32, f([0, 0, 1, 1, 0.9, 2, 0, 0, 1, 1, 0.1, 0])),
        'boxes_score_class',
      );
      expect(fused.scores, f([0.9, 0.1]));
      expect(fused.classes, f([2, 0]));
      expect(fused.numClasses, isNull);
    });

    test('a tensor that cannot hold the layout is rejected', () {
      expect(
        () => splitFusedDetections(Tensor([1, 2, 4], DType.float32, Float32List(8)), 'boxes_scores'),
        throwsA(isA<PipelineException>()),
      );
    });

    test('rowMajor transposes [1, 4, N] boxes and leaves [1, N, 4] alone', () {
      final expected = f([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
      expect(rowMajor(Tensor([1, 3, 4], DType.float32, expected), rowWidth: 4), expected);
      expect(
        rowMajor(Tensor([1, 4, 3], DType.float32, f([1, 5, 9, 2, 6, 10, 3, 7, 11, 4, 8, 12])), rowWidth: 4),
        expected,
      );
    });

    test('coordinate space is read off the values', () {
      expect(detectCoordinateSpace(f([0.1, 0.2, 0.9, 1.02])), 'normalized');
      expect(detectCoordinateSpace(f([12, 40, 300, 280])), 'pixel');
      expect(detectCoordinateSpace(f([0.5, 1.2, 2.5, 3.0])), isNull);
      expect(detectCoordinateSpace(f([0, 0, 0, 0])), isNull);
    });
  });

  group('sequences', () {
    test('CTC greedy decode collapses repeats and blanks', () {
      // vocab: 0 blank, 1 'h', 2 'i', 3 '|'
      final vocab = ['<pad>', 'h', 'i', '|'];
      final ids = [1, 1, 0, 2, 3, 1, 0, 1];
      final logits = Float32List(ids.length * 4);
      for (var t = 0; t < ids.length; t++) {
        logits[t * 4 + ids[t]] = 1;
      }
      expect(ctcGreedyDecode(logits, 4, vocabulary: vocab), 'hi hh');
    });

    test('segmentation argmax over [1, H, W, C]', () {
      final m = segmentationClassMap(f([0.1, 0.9, 0.8, 0.2]), [1, 1, 2, 2]);
      expect([m.height, m.width], [1, 2]);
      expect(m.classes, [1, 0]);
    });

    test('segmentation class indices [1, H, W]', () {
      final m = segmentationClassMap(f([3, 7]), [1, 1, 2]);
      expect(m.classes, [3, 7]);
    });
  });
}
