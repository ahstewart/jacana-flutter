import 'dart:math' as math;
import 'dart:typed_data';

/// A discrete Fourier transform of any length (mixed radix), so Whisper's
/// 400-sample window needs no padding to a power of two.
class Dft {
  final int length;
  final Float64List _cos;
  final Float64List _sin;
  final List<int> _factors;

  Dft(this.length)
      : _cos = Float64List(length),
        _sin = Float64List(length),
        _factors = _primeFactors(length) {
    for (var i = 0; i < length; i++) {
      _cos[i] = math.cos(2 * math.pi * i / length);
      _sin[i] = -math.sin(2 * math.pi * i / length);
    }
  }

  static List<int> _primeFactors(int n) {
    final factors = <int>[];
    for (var p = 2; p * p <= n; p++) {
      while (n % p == 0) {
        factors.add(p);
        n ~/= p;
      }
    }
    if (n > 1) factors.add(n);
    return factors;
  }

  /// Transforms the real signal [input]; the spectrum is written to [re] and
  /// [im] (each [length] long).
  void forward(Float64List input, Float64List re, Float64List im) {
    _transform(input, 0, 1, length, 0, re, im, 0);
  }

  void _transform(
    Float64List input,
    int offset,
    int stride,
    int n,
    int depth,
    Float64List re,
    Float64List im,
    int out,
  ) {
    if (n == 1) {
      re[out] = input[offset];
      im[out] = 0;
      return;
    }
    final p = _factors[depth];
    final m = n ~/ p;
    for (var q = 0; q < p; q++) {
      _transform(input, offset + q * stride, stride * p, m, depth + 1, re, im, out + q * m);
    }
    // Combine the p sub-transforms: X[k + r*m] = sum_q w^(q*(k + r*m)) * Y_q[k].
    final step = length ~/ n;
    final tRe = Float64List(p), tIm = Float64List(p);
    for (var k = 0; k < m; k++) {
      for (var q = 0; q < p; q++) {
        tRe[q] = re[out + q * m + k];
        tIm[q] = im[out + q * m + k];
      }
      for (var r = 0; r < p; r++) {
        var sumRe = 0.0, sumIm = 0.0;
        final bin = k + r * m;
        for (var q = 0; q < p; q++) {
          final w = (q * bin * step) % length;
          sumRe += tRe[q] * _cos[w] - tIm[q] * _sin[w];
          sumIm += tRe[q] * _sin[w] + tIm[q] * _cos[w];
        }
        re[out + bin] = sumRe;
        im[out + bin] = sumIm;
      }
    }
  }
}

double _hzToMel(double hz) {
  const linearStep = 200.0 / 3;
  const logStart = 1000.0;
  final logStep = math.log(6.4) / 27.0;
  return hz < logStart ? hz / linearStep : logStart / linearStep + math.log(hz / logStart) / logStep;
}

double _melToHz(double mel) {
  const linearStep = 200.0 / 3;
  const logStart = 1000.0;
  final logStep = math.log(6.4) / 27.0;
  final logStartMel = logStart / linearStep;
  return mel < logStartMel ? mel * linearStep : logStart * math.exp(logStep * (mel - logStartMel));
}

/// Triangular mel filters on the Slaney scale with Slaney area normalization
/// (what librosa and Whisper use), row-major `[nMels, nFft ~/ 2 + 1]`.
Float64List melFilterbank({required int sampleRate, required int nFft, required int nMels}) {
  final bins = nFft ~/ 2 + 1;
  final melMax = _hzToMel(sampleRate / 2);
  final edges = [for (var i = 0; i < nMels + 2; i++) _melToHz(melMax * i / (nMels + 1))];
  final filters = Float64List(nMels * bins);
  for (var m = 0; m < nMels; m++) {
    final lower = edges[m], center = edges[m + 1], upper = edges[m + 2];
    final norm = 2.0 / (upper - lower);
    for (var b = 0; b < bins; b++) {
      final hz = b * sampleRate / nFft;
      final weight = math.min((hz - lower) / (center - lower), (upper - hz) / (upper - center));
      if (weight > 0) filters[m * bins + b] = weight * norm;
    }
  }
  return filters;
}

/// The `log_mel_spectrogram` step: Whisper's audio features.
///
/// [samples] is mono PCM at [sampleRate]; it is trimmed or zero-padded to
/// `frames * hopLength` samples. The result is row-major `[nMels, frames]`:
/// a Hann-windowed STFT (centered, reflect-padded), power spectrum, mel
/// filterbank, log10, clamped to 8 below the maximum and scaled to about
/// [-1, 1].
Float32List logMelSpectrogram(
  Float32List samples, {
  required int nMels,
  required int frames,
  int sampleRate = 16000,
  int nFft = 400,
  int hopLength = 160,
}) {
  final length = frames * hopLength;
  final half = nFft ~/ 2;
  // Reflect padding of half a window on both sides, as torch.stft(center=True).
  double at(int i) {
    if (i < 0) i = -i;
    if (i >= length) i = 2 * (length - 1) - i;
    return (i >= 0 && i < samples.length) ? samples[i] : 0.0;
  }

  final window = Float64List.fromList([
    for (var i = 0; i < nFft; i++) 0.5 - 0.5 * math.cos(2 * math.pi * i / nFft),
  ]);
  final bins = half + 1;
  final filters = melFilterbank(sampleRate: sampleRate, nFft: nFft, nMels: nMels);
  final dft = Dft(nFft);
  final frame = Float64List(nFft), re = Float64List(nFft), im = Float64List(nFft);
  final power = Float64List(bins);
  final out = Float32List(nMels * frames);
  const floor = -10.0; // log10 of the 1e-10 clamp

  var peak = floor;
  for (var t = 0; t < frames; t++) {
    final start = t * hopLength - half;
    var silent = true;
    for (var i = 0; i < nFft; i++) {
      final value = at(start + i);
      if (value != 0) silent = false;
      frame[i] = value * window[i];
    }
    if (silent) {
      // Padding after the audio: skip the transform.
      for (var m = 0; m < nMels; m++) {
        out[m * frames + t] = floor;
      }
      continue;
    }
    dft.forward(frame, re, im);
    for (var b = 0; b < bins; b++) {
      power[b] = re[b] * re[b] + im[b] * im[b];
    }
    for (var m = 0; m < nMels; m++) {
      var energy = 0.0;
      final row = m * bins;
      for (var b = 0; b < bins; b++) {
        final weight = filters[row + b];
        if (weight != 0) energy += weight * power[b];
      }
      final value = math.log(math.max(energy, 1e-10)) / math.ln10;
      if (value > peak) peak = value;
      out[m * frames + t] = value;
    }
  }
  for (var i = 0; i < out.length; i++) {
    out[i] = (math.max(out[i], peak - 8.0) + 4.0) / 4.0;
  }
  return out;
}
