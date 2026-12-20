# jacana_cli

Runs a Jacana pipeline without a phone: a `.tflite` model plus a pipeline
config, executed by the same engine the app uses (`jacana_pipeline`) on the
LiteRT C runtime. The backend uses it to verify generated configs; you can use
it to try a config by hand.

```
jacana run     --model m.tflite --config pipeline.json --image cat.jpg [--labels labels.txt] [--trace] [--json]
jacana run     --assets <folder in the app's download layout> --text "Hello"
jacana inspect --model m.tflite        # the model's real tensors
jacana check   --config pipeline.json  # contract problems, no model needed
```

Exit codes: `0` ran and the output passed every check · `1` the pipeline
failed (the report names the step) · `2` usage error · `3` ran, but the output
failed a sanity check or an expectation (`--expect-label`, `--expect-box`,
`--expect-text`, `--expect-transcript`).

`--json` prints one JSON report: the model's tensors, each block's result,
findings, timing and (with `--trace`) the shape, dtype and value range of every
tensor on the way through.

## Setup

The LiteRT library comes from the `ai-edge-litert` Python package — the same
build the backend validator uses, so both verify against one runtime:

```
pip install ai-edge-litert
dart pub get
dart run bin/jacana.dart inspect --model ../../assets/ssd_mobilenet_v1_objectdetection.tflite
```

To use another build, pass `--litert-lib <path>` or set `JACANA_LITERT_LIB`
(any library exporting the TFLite C API works, including
`libtensorflowlite_c`).

For the backend, compile a standalone executable and point `JACANA_CLI` at it:

```
dart compile exe bin/jacana.dart -o build/jacana
```

## Tests

```
dart test
python tool/fetch_fixtures.py   # optional: GPT-2, YOLOv8, DeepLab, Whisper and Moonshine end-to-end tests
```

The tests run the two models bundled with the app for real. They are skipped
when LiteRT is not installed.
