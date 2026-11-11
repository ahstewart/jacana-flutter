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

/// Linear-interpolation resampling to [targetRate].
Float32List resample(Float32List samples, int sourceRate, int targetRate) {
  if (sourceRate == targetRate || samples.isEmpty) return samples;
  final ratio = sourceRate / targetRate;
  final out = Float32List((samples.length / ratio).ceil());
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

/// The `resample_audio` step: WAV bytes to a waveform of exactly [length]
/// samples at [targetSampleRate] (trimmed or zero-padded).
Float32List wavToModelInput(
  Uint8List wav, {
  required int targetSampleRate,
  required int length,
  bool normalize = true,
}) {
  final audio = decodeWav(wav);
  final samples = Float32List.fromList(
    resample(audio.samples, audio.sampleRate, targetSampleRate),
  );
  if (normalize) peakNormalize(samples);
  final out = Float32List(length);
  out.setRange(0, math.min(length, samples.length), samples);
  return out;
}
