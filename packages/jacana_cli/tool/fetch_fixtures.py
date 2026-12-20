"""
Downloads the large model files the optional end-to-end tests use into
.fixtures/ (not committed).

    pip install huggingface_hub
    python tool/fetch_fixtures.py
"""
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

FIXTURES = Path(__file__).resolve().parent.parent / ".fixtures"

# fixture folder -> (repo, files)
MODELS = {
    # Autoregressive text generation; 13 output tensors, one declared.
    "gpt2": ("openai-community/gpt2", ["64-8bits.tflite", "tokenizer.json"]),
    # int8 YOLO head without NMS; boxes [1, 4, N] and per-class scores [1, C, N].
    "yolov8n": ("EdgeFirst/yolov8-det", ["tflite/yolov8n-det-int8.tflite", "labels.txt"]),
    # Quantized segmentation whose output is already class indices.
    "deeplab": ("qualcomm/DeepLabV3-ResNet50", ["DeepLabV3-ResNet50_w8a8.tflite"]),
    # Whisper with the decoding loop inside the graph: mel spectrogram in, token IDs out.
    "whisper_tiny_en": ("nyadla-sys/whisper-tiny.en.tflite", ["whisper-tiny.en.tflite"]),
    # Whisper and Moonshine as `encode` / `decode` signatures; the engine runs the loop.
    "whisper_litert": ("litert-community/whisper-tiny", ["whisper_tiny_30s_i8.tflite"]),
    "moonshine": ("litert-community/moonshine-tiny", ["moonshine_tiny_5s_i8.tflite"]),
}

# The speech repos ship no tokenizer; it comes from the model they were converted from.
TOKENIZERS = {
    "whisper_tiny_en": "openai/whisper-tiny.en",
    "whisper_litert": "openai/whisper-tiny",
    "moonshine": "UsefulSensors/moonshine-tiny",
}
for folder, repo in TOKENIZERS.items():
    MODELS[folder + "/"] = (repo, ["tokenizer.json"])

for folder, (repo, files) in MODELS.items():
    for name in files:
        target = FIXTURES / folder.rstrip("/") / Path(name).name
        if target.exists():
            print(f"ok     {target}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(hf_hub_download(repo, name), target)
        print(f"wrote  {target}")
