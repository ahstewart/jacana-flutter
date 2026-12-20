import 'dart:math' as math;
import 'dart:typed_data';

import 'errors.dart';

/// Decoded PCM audio: mono float samples in [-1, 1].
class PcmAudio {
  final Float32List samples;
  final int sampleRate;

  const PcmAudio(this.samples, this.sampleRate);
}

/// Parses a 16-bit PCM WAV file and mixes it down to mono.
PcmAudio decodeWav(Uint8List wav) {
  if (wav.length < 44) {
    throw PipelineException('resample_audio', 'WAV file too short (${wav.length} bytes)');
  }
  final bytes = ByteData.sublistView(wav);
  bool tag(int at, String id) =>
      at + 4 <= wav.length && String.fromCharCodes(wav, at, at + 4) == id;
  if (!tag(0, 'RIFF') || !tag(8, 'WAVE')) {
    throw PipelineException('resample_audio', 'Not a RIFF/WAVE file');
  }

  // Walk the chunks: `fmt ` is not guaranteed to sit at a fixed offset.
  int? channels, sampleRate, bitDepth, format, dataOffset, dataLength;
  var at = 12;
  while (at + 8 <= wav.length) {
    final size = bytes.getUint32(at + 4, Endian.little);
    if (tag(at, 'fmt ')) {
      format = bytes.getUint16(at + 8, Endian.little);
      channels = bytes.getUint16(at + 10, Endian.little);
      sampleRate = bytes.getUint32(at + 12, Endian.little);
      bitDepth = bytes.getUint16(at + 22, Endian.little);
    } else if (tag(at, 'data')) {
      dataOffset = at + 8;
      // Streamed files write 0 or 0xFFFFFFFF here; trust the file length.
      dataLength = math.min(size == 0 ? wav.length : size, wav.length - dataOffset);
      break;
    }
    at += 8 + size + (size & 1);
  }
  if (channels == null || sampleRate == null || bitDepth == null) {
    throw PipelineException('resample_audio', "WAV 'fmt ' chunk not found");
  }
  if (dataOffset == null || dataLength == null) {
    throw PipelineException('resample_audio', "WAV 'data' chunk not found");
  }
  // 1 = PCM, 0xFFFE = WAVE_FORMAT_EXTENSIBLE (PCM in practice).
  if ((format != 1 && format != 0xFFFE) || bitDepth != 16) {
    throw PipelineException(
      'resample_audio',
      'Only 16-bit PCM WAV is supported (format $format, $bitDepth-bit)',
    );
  }
  if (channels < 1) {
    throw PipelineException('resample_audio', 'WAV has no channels');
  }

  final frames = dataLength ~/ (2 * channels);
  final mono = Float32List(frames);
  for (var i = 0; i < frames; i++) {
    var sum = 0;
    for (var c = 0; c < channels; c++) {
      sum += bytes.getInt16(dataOffset + (i * channels + c) * 2, Endian.little);
    }
    mono[i] = sum / channels / 32768.0;
  }
  return PcmAudio(mono, sampleRate);
}

/// Resamples to [targetRate]: linear interpolation when the rate goes up, a
/// windowed-sinc low-pass when it goes down (a 44.1 or 48 kHz recording has
/// content above the 8 kHz a 16 kHz model can represent; without the filter
/// it folds back into the speech band).
Float32List resample(Float32List samples, int sourceRate, int targetRate) {
  if (sourceRate == targetRate || samples.isEmpty) return samples;
  final ratio = sourceRate / targetRate;
  final out = Float32List((samples.length / ratio).ceil());
  if (ratio > 1) {
    const zeroCrossings = 8;
    final reach = zeroCrossings * ratio;
    for (var i = 0; i < out.length; i++) {
      final pos = i * ratio;
      final first = math.max(0, (pos - reach).ceil());
      final last = math.min(samples.length - 1, (pos + reach).floor());
      var sum = 0.0, weights = 0.0;
      for (var j = first; j <= last; j++) {
        final x = (j - pos) / ratio;
        final sinc = x == 0 ? 1.0 : math.sin(math.pi * x) / (math.pi * x);
        final weight = sinc * (0.5 + 0.5 * math.cos(math.pi * x / zeroCrossings));
        sum += samples[j] * weight;
        weights += weight;
      }
      out[i] = weights == 0 ? 0 : sum / weights;
    }
    return out;
  }
  for (var i = 0; i < out.length; i++) {
    final pos = i * ratio;
    final idx = pos.floor();
    final frac = pos - idx;
    if (idx + 1 < samples.length) {
      out[i] = samples[idx] * (1.0 - frac) + samples[idx + 1] * frac;
    } else if (idx < samples.length) {
      out[i] = samples[idx];
    }
  }
  return out;
}

/// Scales [samples] in place so the loudest one has magnitude 1.
void peakNormalize(Float32List samples) {
  var peak = 0.0;
  for (final s in samples) {
    if (s.abs() > peak) peak = s.abs();
  }
  if (peak == 0) return;
  for (var i = 0; i < samples.length; i++) {
    samples[i] /= peak;
  }
}

/// WAV bytes to mono samples at [targetSampleRate], optionally peak-normalized.
Float32List wavToSamples(Uint8List wav, {required int targetSampleRate, bool normalize = false}) {
  final audio = decodeWav(wav);
  final samples = Float32List.fromList(
    resample(audio.samples, audio.sampleRate, targetSampleRate),
  );
  if (normalize) peakNormalize(samples);
  return samples;
}

/// Cuts [sampleCount] samples of audio into consecutive windows of at most
/// [windowLength] samples, as (start, end) pairs.
///
/// A window that is followed by more audio ends at the quietest point of its
/// last 40%, so that cuts fall between words rather than inside them. A final
/// piece shorter than a quarter of a second is dropped: a model asked to
/// transcribe a sliver of audio invents words for it.
List<(int, int)> audioWindows(Float32List samples, int windowLength, {required int sampleRate}) {
  final total = samples.length;
  if (total <= windowLength) return [(0, total)];
  final frame = math.max(2, sampleRate ~/ 20); // 50 ms
  final minTail = sampleRate ~/ 4;
  final windows = <(int, int)>[];
  var start = 0;
  while (total - start > windowLength) {
    var cut = start + windowLength, quietest = double.infinity;
    final earliest = start + (windowLength * 0.6).round();
    for (var c = start + windowLength - frame ~/ 2; c >= earliest; c -= frame ~/ 2) {
      var energy = 0.0;
      for (var k = c - frame ~/ 2; k < c + frame ~/ 2; k++) {
        energy += samples[k] * samples[k];
      }
      if (energy < quietest) {
        quietest = energy;
        cut = c;
      }
    }
    windows.add((start, cut));
    start = cut;
  }
  if (total - start >= minTail) windows.add((start, total));
  return windows;
}

/// Samples [start]..[end] of [samples], zero-padded to [windowLength].
Float32List audioWindow(Float32List samples, int start, int end, int windowLength) {
  final out = Float32List(windowLength);
  final count = math.max(0, math.min(windowLength, math.min(end, samples.length) - start));
  if (count > 0) out.setRange(0, count, samples, start);
  return out;
}

/// The `resample_audio` step: WAV bytes to a waveform of exactly [length]
/// samples at [targetSampleRate] (trimmed or zero-padded).
Float32List wavToModelInput(
  Uint8List wav, {
  required int targetSampleRate,
  required int length,
  bool normalize = true,
}) =>
    audioWindow(
      wavToSamples(wav, targetSampleRate: targetSampleRate, normalize: normalize),
      0,
      length,
      length,
    );
