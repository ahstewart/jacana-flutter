# jacana_pipeline

The Jacana pipeline engine: everything between a raw input (image, text, WAV)
and a typed result (classes, boxes, mask, text), driven by a pipeline config.

Pure Dart — no Flutter, no TFLite. A model is reached only through the
`TensorRuntime` interface, so the same engine runs

- in the app, on tflite_flutter (`lib/core/services/tflite_runtime.dart`),
- in `jacana_cli`, on the LiteRT C library, to verify configs on a server,
- in `dart test`, on fake runtimes.

```dart
final engine = PipelineEngine(
  spec: PipelineSpec.fromJson(configMap),
  runtime: runtime,
  assets: PipelineAssets(labels: labels, tokenizer: tokenizer),
);
final results = await engine.run({'image': decodedImage});
```

`package:jacana_pipeline/worker.dart` runs an engine in a background isolate
(`PipelineWorker`), which is how the app keeps inference off the UI thread.

## Speech

Audio inputs take WAV bytes. Three kinds of speech model are supported:

- CTC models (wav2vec2): `resample_audio`, then `ctc_decode`.
- Whisper with the decoding loop inside the graph: `log_mel_spectrogram`, then
  `decode_tokens`.
- An encoder with a decoder signature beside it (Whisper and Moonshine as
  published by litert-community): the default entry point is the encoder, and
  `generate` with `mode: encoder_decoder` runs the decoder signature one token
  at a time. The runtime has to implement `MultiSignatureRuntime` for this.

A recording longer than the model's window (30 s for Whisper, 5 s for
Moonshine) is cut at quiet points, run window by window, and the transcripts
are joined.

## The contract

What a config may contain is defined by the backend's `pipeline_schema.py`.
`contract/pipeline.contract.json` is its export and `lib/src/contract.g.dart`
is generated from that. After changing the contract:

```
python export_contract.py                # in jacana-backend/backend
dart run tool/generate_contract.dart     # here
```

A test fails when the generated file is stale or when the engine's step
handlers and the contract's steps differ.

## Tests

```
dart test
python tool/tokenizer_goldens.py   # fetches the reference tokenizer files
python tool/mel_goldens.py         # regenerates the log-mel reference values
```

`test/tokenizer_test.dart` checks the tokenizer against the Hugging Face
`tokenizers` library for ten tokenizer families; a family whose (uncommitted)
`tokenizer.json` is absent is skipped. `test/mel_test.dart` checks the log-mel
spectrogram against Whisper's published filterbank applied to a NumPy STFT.
