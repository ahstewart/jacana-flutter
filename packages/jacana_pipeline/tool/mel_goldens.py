"""
Regenerates the reference values for the log-mel spectrogram test.

The reference is OpenAI Whisper's own recipe: its published mel filterbank
(whisper/assets/mel_filters.npz, downloaded into test/.fixtures/, not
committed) applied to a NumPy STFT. The Dart implementation computes its own
filterbank and transform and must reproduce test/goldens/mel.json.

    pip install numpy
    python tool/mel_goldens.py
"""
import json
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FILTERS = ROOT / "test" / ".fixtures" / "mel_filters.npz"
GOLDENS = ROOT / "test" / "goldens" / "mel.json"
FILTERS_URL = "https://github.com/openai/whisper/raw/main/whisper/assets/mel_filters.npz"

SAMPLE_RATE, N_FFT, HOP = 16000, 400, 160


def test_signal(count: int) -> np.ndarray:
    """Two tones, one of them sweeping, plus noise. test/mel_test.dart builds the same signal."""
    n = np.arange(count, dtype=np.float64)
    seed, noise = 12345, np.empty(count)
    for i in range(count):
        seed = (seed * 1103515245 + 12345) % 2147483648
        noise[i] = seed / 1073741824.0 - 1.0
    sweep = 1000.0 + 1500.0 * n / count
    signal = (0.5 * np.sin(2 * np.pi * 440.0 * n / SAMPLE_RATE)
              + 0.3 * np.sin(2 * np.pi * sweep * n / SAMPLE_RATE)
              + 0.1 * noise)
    return signal.astype(np.float32)


def log_mel(audio: np.ndarray, filters: np.ndarray, frames: int) -> np.ndarray:
    """whisper.audio.log_mel_spectrogram, with NumPy in place of torch.stft."""
    padded = np.zeros(frames * HOP, dtype=np.float64)
    padded[: min(len(audio), len(padded))] = audio[: len(padded)]
    padded = np.pad(padded, N_FFT // 2, mode="reflect")
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)
    power = np.stack([
        np.abs(np.fft.rfft(padded[t * HOP: t * HOP + N_FFT] * window)) ** 2 for t in range(frames)
    ], axis=1)
    spec = np.log10(np.maximum(filters @ power, 1e-10))
    spec = np.maximum(spec, spec.max() - 8.0)
    return (spec + 4.0) / 4.0


if not FILTERS.exists():
    FILTERS.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(FILTERS_URL, FILTERS)
bank = np.load(FILTERS)

goldens = {"filters": {}, "spectrograms": []}
for n_mels in (80, 128):
    filters = bank[f"mel_{n_mels}"].astype(np.float64)
    goldens["filters"][str(n_mels)] = {
        "sums": [round(float(v), 8) for v in filters.sum(axis=1)],
        "peaks": [int(v) for v in filters.argmax(axis=1)],
    }
    # 2 s of signal in a 3 s window: the last second is padding.
    frames = 300
    spec = log_mel(test_signal(2 * SAMPLE_RATE), filters, frames)
    columns = list(range(0, frames, 13))
    goldens["spectrograms"].append({
        "n_mels": n_mels, "frames": frames, "samples": 2 * SAMPLE_RATE,
        "columns": columns,
        "values": [[round(float(v), 5) for v in spec[:, c]] for c in columns],
        "mean": round(float(spec.mean()), 6),
    })

GOLDENS.write_text(json.dumps(goldens) + "\n", encoding="utf-8")
print(f"wrote {GOLDENS} ({GOLDENS.stat().st_size} bytes)")
