import 'dart:typed_data';

import 'package:image/image.dart' as img;
import 'package:jacana_pipeline/jacana_pipeline.dart';
import 'package:test/test.dart';

/// 2×1 image: pixel (0,0) = (10,20,30), pixel (1,0) = (40,50,60).
img.Image twoPixels() {
  final image = img.Image(width: 2, height: 1);
  image.setPixelRgb(0, 0, 10, 20, 30);
  image.setPixelRgb(1, 0, 40, 50, 60);
  return image;
}

const mean = [0.485, 0.456, 0.406];
const std = [0.229, 0.224, 0.225];
double ms(int p, int c) => (p / 255.0 - mean[c]) / std[c];

void main() {
  group('ImageGeometry.fromShape', () {
    test('detects NHWC', () {
      final g = ImageGeometry.fromShape([1, 224, 224, 3]);
      expect([g.height, g.width, g.channels, g.layout], [224, 224, 3, DataLayout.nhwc]);
    });

    test('detects NCHW (previously resized to 224×3)', () {
      final g = ImageGeometry.fromShape([1, 3, 224, 224]);
      expect([g.height, g.width, g.channels, g.layout], [224, 224, 3, DataLayout.nchw]);
    });

    test('uses hint when ambiguous', () {
      final g = ImageGeometry.fromShape([1, 3, 3, 3], hint: DataLayout.nchw);
      expect(g.layout, DataLayout.nchw);
    });
  });

  group('Normalization', () {
    test('mean_stddev normalizes every channel of every pixel', () {
      // Regression: the old loop overwrote R with G, skipped slots and strode 7.
      final t = imageToTensor(
        twoPixels(),
        const ImageGeometry(1, 2, 3, DataLayout.nhwc),
        normalization: MeanStdNormalization(mean, std),
      );
      final v = t.data as Float32List;
      final expected = [ms(10, 0), ms(20, 1), ms(30, 2), ms(40, 0), ms(50, 1), ms(60, 2)];
      for (var i = 0; i < 6; i++) {
        expect(v[i], closeTo(expected[i], 1e-5), reason: 'index $i');
      }
      expect(t.shape, [1, 1, 2, 3]);
    });

    test('scale_shift maps 0..255 to -1..1', () {
      final n = Normalization.fromParams({'method': 'scale_shift', 'scale': 1 / 127.5, 'shift': -1.0});
      expect(n.apply(0, 0), closeTo(-1, 1e-6));
      expect(n.apply(255, 0), closeTo(1, 1e-6));
    });

    test('scale_div and legacy normalize_uniform', () {
      expect(Normalization.fromParams({'method': 'scale_div', 'value': 255.0}).apply(51, 0), closeTo(0.2, 1e-6));
      expect(Normalization.fromParams({'method': 'normalize_uniform'}).apply(255, 0), closeTo(1, 1e-6));
    });

    test('mean_stddev in 0-255 space', () {
      final n = MeanStdNormalization([127.5], [127.5]);
      expect(n.apply(0, 2), closeTo(-1, 1e-6));
    });

    test('unknown method fails fast', () {
      expect(() => Normalization.fromParams({'method': 'magic'}), throwsA(isA<PipelineException>()));
    });
  });

  group('imageToTensor layouts and dtypes', () {
    test('NCHW is channel-major even when normalized (previously HWC data in CHW shape)', () {
      final t = imageToTensor(
        twoPixels(),
        const ImageGeometry(1, 2, 3, DataLayout.nchw),
        normalization: MeanStdNormalization(mean, std),
      );
      final v = t.data as Float32List;
      final expected = [ms(10, 0), ms(40, 0), ms(20, 1), ms(50, 1), ms(30, 2), ms(60, 2)];
      for (var i = 0; i < 6; i++) {
        expect(v[i], closeTo(expected[i], 1e-5), reason: 'index $i');
      }
      expect(t.shape, [1, 3, 1, 2]);
    });

    test('float32 without normalization divides by 255', () {
      final t = imageToTensor(twoPixels(), const ImageGeometry(1, 2, 3, DataLayout.nhwc));
      expect((t.data as Float32List)[3], closeTo(40 / 255, 1e-6));
    });

    test('BGR order', () {
      final t = imageToTensor(twoPixels(), const ImageGeometry(1, 2, 3, DataLayout.nhwc),
          dtype: DType.uint8, colorOrder: 'BGR');
      expect(t.data, Uint8List.fromList([30, 20, 10, 60, 50, 40]));
    });

    test('uint8 passes raw pixels', () {
      final t = imageToTensor(twoPixels(), const ImageGeometry(1, 2, 3, DataLayout.nhwc), dtype: DType.uint8);
      expect(t.data, Uint8List.fromList([10, 20, 30, 40, 50, 60]));
    });

    test('int8 quantizes the normalized value', () {
      // real = p/255, scale 1/255, zp -128  =>  q = p - 128
      final t = imageToTensor(twoPixels(), const ImageGeometry(1, 2, 3, DataLayout.nhwc),
          dtype: DType.int8, quant: const QuantParams(1 / 255, -128));
      expect(t.data, Int8List.fromList([-118, -108, -98, -88, -78, -68]));
    });

    test('int8 with scale_shift and quant params', () {
      // real in [-1, 1], scale 1/128, zp 0
      final t = imageToTensor(twoPixels(), const ImageGeometry(1, 2, 3, DataLayout.nhwc),
          dtype: DType.int8,
          normalization: const ScaleShiftNormalization(1 / 127.5, -1),
          quant: const QuantParams(1 / 128, 0));
      expect((t.data as Int8List)[0], ((10 / 127.5 - 1) * 128).round());
    });

    test('grayscale input uses luminance', () {
      final t = imageToTensor(twoPixels(), const ImageGeometry(1, 2, 1, DataLayout.nhwc), dtype: DType.uint8);
      expect(t.shape, [1, 1, 2, 1]);
      expect((t.data as Uint8List)[0], (0.299 * 10 + 0.587 * 20 + 0.114 * 30).round());
    });

    test('resizes to the geometry', () {
      final t = imageToTensor(img.Image(width: 50, height: 40), const ImageGeometry(8, 6, 3, DataLayout.nhwc));
      expect(t.shape, [1, 8, 6, 3]);
      expect(t.length, 8 * 6 * 3);
    });
  });
}
