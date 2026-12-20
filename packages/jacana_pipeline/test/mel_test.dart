import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:jacana_pipeline/jacana_pipeline.dart';
import 'package:test/test.dart';

/// The signal tool/mel_goldens.py analyses.
Float32List testSignal(int count) {
  final out = Float32List(count);
  var seed = 12345;
  for (var n = 0; n < count; n++) {
    seed = (seed * 1103515245 + 12345) % 2147483648;
    final noise = seed / 1073741824.0 - 1.0;
    final sweep = 1000.0 + 1500.0 * n / count;
    out[n] = 0.5 * math.sin(2 * math.pi * 440.0 * n / 16000) +
        0.3 * math.sin(2 * math.pi * sweep * n / 16000) +
        0.1 * noise;
  }
  return out;
}

void main() {
  final goldens = jsonDecode(File('test/goldens/mel.json').readAsStringSync()) as Map<String, dynamic>;

  test('the transform matches a direct DFT for a length that is not a power of two', () {
    const n = 60; // 2 * 2 * 3 * 5
    final input = Float64List.fromList([for (var i = 0; i < n; i++) math.sin(i * 0.7) + 0.3 * math.cos(i * 2.1)]);
    final re = Float64List(n), im = Float64List(n);
    Dft(n).forward(input, re, im);
    for (var k = 0; k < n; k++) {
      var sumRe = 0.0, sumIm = 0.0;
      for (var i = 0; i < n; i++) {
        sumRe += input[i] * math.cos(2 * math.pi * k * i / n);
        sumIm -= input[i] * math.sin(2 * math.pi * k * i / n);
      }
      expect(re[k], closeTo(sumRe, 1e-9), reason: 're[$k]');
      expect(im[k], closeTo(sumIm, 1e-9), reason: 'im[$k]');
    }
  });

  for (final nMels in [80, 128]) {
    test('the $nMels-band mel filterbank is Whisper\'s', () {
      final expected = (goldens['filters'] as Map<String, dynamic>)['$nMels'] as Map<String, dynamic>;
      final filters = melFilterbank(sampleRate: 16000, nFft: 400, nMels: nMels);
      const bins = 201;
      for (var m = 0; m < nMels; m++) {
        var sum = 0.0, peak = 0;
        for (var b = 0; b < bins; b++) {
          sum += filters[m * bins + b];
          if (filters[m * bins + b] > filters[m * bins + peak]) peak = b;
        }
        expect(sum, closeTo(((expected['sums'] as List)[m] as num).toDouble(), 1e-5), reason: 'filter $m sum');
        expect(peak, (expected['peaks'] as List)[m], reason: 'filter $m peak');
      }
    });
  }

  for (final golden in (goldens['spectrograms'] as List).cast<Map<String, dynamic>>()) {
    final nMels = golden['n_mels'] as int, frames = golden['frames'] as int;
    test('log-mel spectrogram with $nMels bands matches the Whisper reference', () {
      final spec = logMelSpectrogram(testSignal(golden['samples'] as int), nMels: nMels, frames: frames);
      expect(spec.length, nMels * frames);
      final columns = (golden['columns'] as List).cast<int>();
      final values = golden['values'] as List;
      var worst = 0.0;
      for (final (i, column) in columns.indexed) {
        for (var m = 0; m < nMels; m++) {
          final diff = (spec[m * frames + column] - ((values[i] as List)[m] as num)).abs();
          if (diff > worst) worst = diff;
        }
      }
      expect(worst, lessThan(2e-4));
      final mean = spec.reduce((a, b) => a + b) / spec.length;
      expect(mean, closeTo((golden['mean'] as num).toDouble(), 1e-4));
    });
  }

  test('audio longer than the window is cut, shorter audio is padded with silence', () {
    final long = logMelSpectrogram(testSignal(16000), nMels: 80, frames: 50);
    expect(long.length, 80 * 50);
    final short = logMelSpectrogram(testSignal(1600), nMels: 80, frames: 50);
    // Frames well past the audio all hold the floor value.
    expect(short[49], short[40]);
    expect(short[5], greaterThan(short[49]));
  });
}
