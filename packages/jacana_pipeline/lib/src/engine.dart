import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:image/image.dart' as img;

import 'activation.dart';
import 'audio.dart';
import 'classification.dart';
import 'config.dart';
import 'detection.dart';
import 'errors.dart';
import 'image_ops.dart';
import 'mel.dart';
import 'outputs.dart';
import 'runtime.dart';
import 'sequence.dart';
import 'tensor.dart';
import 'text.dart';
import 'trace.dart';
import 'vision_decode.dart';

/// Files a pipeline needs besides the model, already loaded by the host.
class PipelineAssets {
  /// One label per line of the labels file.
  final List<String>? labels;
  final TextTokenizer? tokenizer;

  /// CTC vocabulary, index = token ID. Falls back to [labels].
  final List<String>? vocabulary;

  const PipelineAssets({this.labels, this.tokenizer, this.vocabulary});
}

/// Runs a pipeline config end to end: preprocess → model → postprocess.
///
/// This is the one implementation of the pipeline contract. The app and
/// jacana-cli both run it; they differ only in the [TensorRuntime] they pass.
class PipelineEngine {
  /// Steps this engine implements. A test checks these against the contract.
  static const preprocessSteps = {
    'resize_image', 'normalize', 'format', 'tokenize', 'resample_audio', 'log_mel_spectrogram', //
  };
  static const postprocessSteps = {
    'apply_activation', 'map_labels', 'filter_by_score', 'decode_boxes', 'apply_nms',
    'generate', 'decode_tokens', 'decode_segmentation_mask', 'ctc_decode', 'decode_image', //
  };

  /// Contract steps that need a host-specific runtime (flutter_gemma) and are
  /// therefore not run by this engine.
  static const hostSteps = {'mediapipe_generate'};

  final PipelineSpec spec;
  final TensorRuntime runtime;
  final PipelineAssets assets;
  final PipelineTrace? trace;

  /// Asked between generated tokens; returning true ends generation early
  /// with the text produced so far. Lets a host cancel a long generation.
  final FutureOr<bool> Function()? shouldStop;
  final math.Random _random;

  /// Model tensor index for each declared input / output.
  late final List<int> _inputSlots;
  late final List<int> _outputSlots;

  PipelineEngine({
    required this.spec,
    required this.runtime,
    this.assets = const PipelineAssets(),
    this.trace,
    this.shouldStop,
    math.Random? random,
  }) : _random = random ?? math.Random() {
    if (spec.isMediaPipe) {
      throw PipelineException(
        'engine',
        "framework 'mediapipe_litert' models are run by the host's LLM runtime, not the tensor engine",
      );
    }
    final problems = spec.problems();
    if (problems.isNotEmpty) {
      throw PipelineException('config', 'Invalid pipeline config:\n- ${problems.join('\n- ')}');
    }
    _inputSlots = _bind('inputs', spec.inputs, runtime.inputs);
    _outputSlots = _bind('outputs', spec.outputs, runtime.outputs);
  }

  /// Binds declared tensors to model tensors: by name when every declared
  /// name exists in the model, otherwise by position.
  List<int> _bind(String kind, List<TensorSpec> declared, List<TensorInfo> actual) {
    if (declared.length > actual.length) {
      throw PipelineException(
        kind,
        'The pipeline declares ${declared.length} $kind but the model has ${actual.length}: $actual',
      );
    }
    final byName = {for (final (i, t) in actual.indexed) t.name: i};
    if (byName.length == actual.length && declared.every((d) => byName.containsKey(d.name))) {
      return [for (final d in declared) byName[d.name]!];
    }
    trace?.note(kind, 'Declared names do not match the model; binding by position', {
      'declared': [for (final d in declared) d.name],
      'model': [for (final t in actual) t.name],
    });
    return [for (var i = 0; i < declared.length; i++) i];
  }

  /// Runs the pipeline.
  ///
  /// [inputs] is keyed by declared input name. Values are an `img.Image` for
  /// image blocks, a `String` for text blocks, WAV bytes (`Uint8List`) for
  /// audio blocks, or a ready [Tensor]. Integer inputs named like an attention
  /// mask or token-type IDs are derived from the text input when not given.
  ///
  /// Audio longer than the model's window is run window by window and the
  /// transcripts are joined.
  ///
  /// Returns one result per postprocessing block, keyed by `output_name`.
  Future<Map<String, PipelineOutput>> run(Map<String, Object?> inputs) async {
    final declaredNames = {for (final t in spec.inputs) t.name};
    for (final name in inputs.keys) {
      if (!declaredNames.contains(name)) {
        throw PipelineException('preprocess', "Unknown input '$name'. Declared inputs: $declaredNames");
      }
    }

    // Configs sometimes give `attention_mask` its own tokenize block, and hosts
    // hand the same text to every input. Such inputs are derived from the
    // real text input instead of being filled with token IDs.
    bool isDerivedText(int i) =>
        spec.blockForInput(spec.inputs[i].name)?.expectsType == 'text' &&
        _TextInput.derivedRole(runtime.inputs[_inputSlots[i]]) != null;
    final hasPrimaryText = [
      for (var i = 0; i < spec.inputs.length; i++)
        spec.blockForInput(spec.inputs[i].name)?.expectsType == 'text' && !isDerivedText(i),
    ].contains(true);

    final feeds = List<Tensor?>.filled(runtime.inputs.length, null);
    _TextInput? text;
    _AudioInput? audio;
    for (final (i, declared) in spec.inputs.indexed) {
      final value = inputs[declared.name];
      if (value == null) continue;
      if (value is! Tensor && hasPrimaryText && isDerivedText(i)) continue;
      final slot = _inputSlots[i];
      final info = runtime.inputs[slot];
      final block = spec.blockForInput(declared.name);
      if (value is Tensor) {
        feeds[slot] = value;
      } else if (block == null) {
        throw PipelineException(
          'preprocess',
          "Input '${declared.name}' has no preprocessing block, so it must be given as a Tensor",
        );
      } else {
        switch (block.expectsType) {
          case 'image':
            feeds[slot] = _preprocessImage(block, value, info, declared);
          case 'text':
            text = _tokenize(block, value, info, slot);
            feeds[slot] = text.tensor(text.promptIds);
          case 'audio':
            if (audio != null) {
              throw PipelineException('preprocess', 'Only one audio input is supported');
            }
            audio = _prepareAudio(block, value, info, slot);
            feeds[slot] = audio.tensor(0);
          default:
            throw PipelineException('preprocess', "Unsupported expects_type '${block.expectsType}'");
        }
      }
      trace?.tensor('preprocess', info.name, feeds[slot]!);
    }

    for (var slot = 0; slot < feeds.length; slot++) {
      if (feeds[slot] != null) continue;
      final info = runtime.inputs[slot];
      final role = text == null ? null : _TextInput.derivedRole(info);
      if (role == null) {
        throw PipelineException(
          'preprocess',
          "No value for model input '${info.name}'. Provided: ${inputs.keys.toList()}",
        );
      }
      text!.derived[slot] = role;
      feeds[slot] = text.derivedTensor(role, text.promptIds.length, info);
      trace?.note('preprocess', "Derived '${info.name}' ($role) from the text input");
    }
    final modelInputs = [for (final f in feeds) f!];

    var results = await _runModel(modelInputs, text);
    if (audio != null && audio.windows.length > 1) {
      trace?.note('preprocess', 'The audio is longer than the model window; running ${audio.windows.length} windows', {
        'window_seconds': audio.windowLength / audio.sampleRate,
        'audio_seconds': audio.samples.length / audio.sampleRate,
        'cuts_at_seconds': [for (final w in audio.windows.skip(1)) w.$1 / audio.sampleRate],
      });
      for (var w = 1; w < audio.windows.length; w++) {
        if (shouldStop != null && await shouldStop!()) break;
        modelInputs[audio.slot] = audio.tensor(w);
        results = _joinWindows(results, await _runModel(modelInputs, text));
      }
    }
    return results;
  }

  /// One pass of model + postprocessing over [modelInputs].
  Future<Map<String, PipelineOutput>> _runModel(List<Tensor> modelInputs, _TextInput? text) async {
    // An autoregressive block drives the model itself, one token at a time.
    final generating = spec.postprocessing.where(_isAutoregressive).firstOrNull;
    List<int>? generated;
    List<Tensor> outputs;
    if (generating != null) {
      if (text == null) {
        throw PipelineException('generate', 'Autoregressive generation needs a text input');
      }
      (generated, outputs) = await _generate(generating, text, modelInputs);
    } else {
      outputs = await runtime.run(modelInputs);
    }
    final named = <String, Tensor>{
      for (final (i, declared) in spec.outputs.indexed)
        if (_outputSlots[i] < outputs.length) declared.name: outputs[_outputSlots[i]],
    };
    for (final entry in named.entries) {
      trace?.tensor('model_output', entry.key, entry.value);
    }

    final results = <String, PipelineOutput>{};
    for (final block in spec.postprocessing) {
      var tokens = identical(block, generating) ? generated : null;
      if (_isEncoderDecoder(block)) {
        // The model call above was the encoder; the decoder signature turns
        // its output into tokens.
        tokens = await _decodeFromEncoder(block, named);
      }
      results[block.outputName] = _postprocess(block, named, generated: tokens);
    }
    return results;
  }

  /// Appends the results of a later audio window to those of earlier ones.
  static Map<String, PipelineOutput> _joinWindows(
    Map<String, PipelineOutput> earlier,
    Map<String, PipelineOutput> later,
  ) =>
      {
        for (final entry in earlier.entries)
          entry.key: switch ((entry.value, later[entry.key])) {
            (final TextOutput a, final TextOutput b) => TextOutput(
              a.interpretation,
              [a.text.trim(), b.text.trim()].where((t) => t.isNotEmpty).join(' '),
              tokenIds: a.tokenIds == null && b.tokenIds == null
                  ? null
                  : [...?a.tokenIds, ...?b.tokenIds],
            ),
            _ => entry.value,
          },
      };

  // ---------------------------------------------------------------- inputs

  Tensor _preprocessImage(
    PreprocessBlockSpec block,
    Object value,
    TensorInfo info,
    TensorSpec declared,
  ) {
    if (value is! img.Image) {
      throw PipelineException('preprocess', "Input '${block.inputName}' expects an image, got ${value.runtimeType}");
    }
    final resize = block.stepNamed('resize_image');
    final normalize = block.stepNamed('normalize');
    final format = block.stepNamed('format');
    for (final step in block.steps) {
      if (!const {'resize_image', 'normalize', 'format'}.contains(step.step)) {
        throw PipelineException(step.step, 'Not an image preprocessing step');
      }
    }

    final layout = format?.string('data_layout');
    final hint = layout == null ? null : DataLayout.parse(layout);
    final geometry = _imageGeometry(info, declared, hint, resize);
    final colorOrder = format?.string('color_space') ?? normalize?.string('color_space') ?? 'RGB';

    // resize → normalize → dtype/quantization/layout happen in one place, so
    // they cannot be applied in the wrong order or to the wrong representation.
    final resized = resizeToGeometry(
      value,
      geometry,
      interpolation: resize?.string('method') == 'nearest_neighbor'
          ? img.Interpolation.nearest
          : img.Interpolation.linear,
    );
    return imageToTensor(
      resized,
      geometry,
      dtype: info.dtype,
      normalization: normalize == null ? null : Normalization.fromParams(normalize.params),
      colorOrder: colorOrder,
      quant: info.quant,
    );
  }

  /// The model's real input shape wins; a model with dynamic spatial
  /// dimensions (reported as 1×1) falls back to the declared shape, then to
  /// the resize_image params.
  ImageGeometry _imageGeometry(
    TensorInfo info,
    TensorSpec declared,
    DataLayout? hint,
    StepSpec? resize,
  ) {
    bool usable(List<int> shape) {
      if (shape.length != 4 || shape.any((d) => d <= 0)) return false;
      final g = ImageGeometry.fromShape(shape, hint: hint);
      return g.height > 1 && g.width > 1;
    }

    if (usable(info.shape)) return ImageGeometry.fromShape(info.shape, hint: hint);
    if (usable(declared.shape)) return ImageGeometry.fromShape(declared.shape, hint: hint);
    final h = resize?.integer('height'), w = resize?.integer('width');
    if (h != null && w != null) {
      final layout = hint ?? DataLayout.nhwc;
      final channelAxis = layout == DataLayout.nhwc ? 3 : 1;
      final channels = info.shape.length == 4 && info.shape[channelAxis] > 0 ? info.shape[channelAxis] : 3;
      return ImageGeometry(h, w, channels, layout);
    }
    throw PipelineException(
      'resize_image',
      "Cannot determine the image size for input '${info.name}' (model shape ${info.shape}, "
          'declared ${declared.shape}) and there is no resize_image step',
    );
  }

  _TextInput _tokenize(PreprocessBlockSpec block, Object value, TensorInfo info, int slot) {
    if (value is! String) {
      throw PipelineException('tokenize', "Input '${block.inputName}' expects text, got ${value.runtimeType}");
    }
    final step = block.stepNamed('tokenize');
    if (step == null) {
      throw PipelineException('tokenize', "Text input '${block.inputName}' has no tokenize step");
    }
    final tokenizer = assets.tokenizer;
    if (tokenizer == null) {
      throw PipelineException(
        'tokenize',
        'No tokenizer loaded. The model needs a tokenizer.json or vocab.txt asset.',
      );
    }
    if (!info.dtype.isInteger) {
      throw PipelineException('tokenize', "Text input '${info.name}' is ${info.dtype.name}, not token IDs");
    }
    // A fixed sequence axis in the model overrides the config's max_length.
    final sequenceAxis = info.shape.length - 1;
    final fixedLength = info.shape.isNotEmpty && info.shape[sequenceAxis] > 1 ? info.shape[sequenceAxis] : null;
    final maxLength = fixedLength ?? step.integer('max_length') ?? 512;
    final promptIds = tokenizer.encode(
      value,
      maxLength: maxLength,
      padding: false,
      truncation: step.flag('truncation') ?? true,
      addSpecialTokens: step.flag('add_special_tokens') ?? true,
    );
    if (promptIds.isEmpty) {
      throw PipelineException('tokenize', 'The text input produced no tokens');
    }
    if (promptIds.length > maxLength) {
      throw PipelineException(
        'tokenize',
        'The text is ${promptIds.length} tokens but the model accepts at most $maxLength',
      );
    }
    final pads = fixedLength != null || (step.flag('padding') ?? true);
    return _TextInput(
      slot: slot,
      promptIds: promptIds,
      paddedLength: pads ? maxLength : null,
      maxLength: maxLength,
      padId: tokenizer.padId,
      dtype: info.dtype,
      rank: info.shape.length,
    );
  }

  /// Decodes the audio once and works out how the model wants it: as a
  /// waveform (`resample_audio`) or as a log-mel spectrogram
  /// (`log_mel_spectrogram`), one model window at a time.
  _AudioInput _prepareAudio(PreprocessBlockSpec block, Object value, TensorInfo info, int slot) {
    final mel = block.stepNamed('log_mel_spectrogram');
    final stepName = mel == null ? 'resample_audio' : 'log_mel_spectrogram';
    if (value is! Uint8List) {
      throw PipelineException(stepName, "Input '${block.inputName}' expects WAV bytes, got ${value.runtimeType}");
    }
    if (info.dtype != DType.float32) {
      throw PipelineException(stepName, "Audio input '${info.name}' is ${info.dtype.name}, not float32");
    }

    if (mel != null) {
      // [1, mel bands, frames] (Whisper) or [1, frames, mel bands]: there are
      // always far more frames than bands.
      final dims = [
        for (final (axis, d) in info.shape.indexed)
          if (d > 1) (axis, d),
      ];
      if (dims.length != 2) {
        throw PipelineException(
          stepName,
          "Input '${info.name}' has shape ${info.shape}; expected mel bands x frames, e.g. [1, 80, 3000]",
        );
      }
      final bandsFirst = dims[0].$2 <= dims[1].$2;
      final nMels = bandsFirst ? dims[0].$2 : dims[1].$2;
      final frames = bandsFirst ? dims[1].$2 : dims[0].$2;
      final rate = mel.integer('sample_rate') ?? 16000;
      final nFft = mel.integer('n_fft') ?? 400;
      final hop = mel.integer('hop_length') ?? 160;
      return _AudioInput(
        slot: slot,
        samples: wavToSamples(value, targetSampleRate: rate),
        sampleRate: rate,
        windowLength: frames * hop,
        toTensor: (window) {
          var features = logMelSpectrogram(
            window,
            nMels: nMels,
            frames: frames,
            sampleRate: rate,
            nFft: nFft,
            hopLength: hop,
          );
          if (!bandsFirst) {
            final swapped = Float32List(features.length);
            for (var m = 0; m < nMels; m++) {
              for (var t = 0; t < frames; t++) {
                swapped[t * nMels + m] = features[m * frames + t];
              }
            }
            features = swapped;
          }
          return Tensor(List.of(info.shape), DType.float32, features);
        },
      );
    }

    final step = block.stepNamed('resample_audio') ?? const StepSpec('resample_audio');
    final rate = step.integer('target_sample_rate') ?? 16000;
    final fixed = info.shape.isNotEmpty && info.shape.last > 1 ? info.shape.last : null;
    final length = fixed ?? (rate * (step.number('max_duration_s') ?? 10.0)).round();
    final shape = switch (info.shape.length) {
      <= 1 => [length],
      2 => [1, length],
      _ => [1, ...List.filled(info.shape.length - 2, 1), length],
    };
    return _AudioInput(
      slot: slot,
      samples: wavToSamples(value, targetSampleRate: rate, normalize: step.flag('normalize') ?? true),
      sampleRate: rate,
      windowLength: length,
      toTensor: (window) => Tensor(shape, DType.float32, window),
    );
  }

  // ------------------------------------------------------------ generation

  static bool _isAutoregressive(PostprocessBlockSpec block) =>
      block.stepNamed('generate')?.string('mode') == 'autoregressive';

  /// The autoregressive decode loop. Returns the generated token IDs
  /// (excluding the prompt) and the outputs of the last model call.
  Future<(List<int>, List<Tensor>)> _generate(
    PostprocessBlockSpec block,
    _TextInput text,
    List<Tensor> feeds,
  ) async {
    final step = block.stepNamed('generate')!;
    final options = GenerationOptions(
      maxNewTokens: step.integer('max_new_tokens') ?? 128,
      temperature: step.number('temperature') ?? 1.0,
      doSample: step.flag('do_sample') ?? false,
      eosTokenId: step.integer('eos_token_id') ?? assets.tokenizer?.eosId,
      repetitionPenalty: step.number('repetition_penalty') ?? 1.3,
    );
    final logitsSlot = _outputSlots[spec.outputs.indexWhere((t) => t.name == block.sourceTensors.first)];

    final ids = [...text.promptIds];
    final generated = <int>[];
    var outputs = const <Tensor>[];
    for (var n = 0; n < options.maxNewTokens; n++) {
      // Sliding window over the most recent tokens the model can take.
      final context = ids.length > text.maxLength ? ids.sublist(ids.length - text.maxLength) : ids;
      feeds[text.slot] = text.tensor(context);
      for (final entry in text.derived.entries) {
        feeds[entry.key] = text.derivedTensor(entry.value, context.length, runtime.inputs[entry.key]);
      }
      outputs = await runtime.run(feeds);

      // Logits are [1, sequence, vocab] (take the last real position; padding
      // sits to the right) or [1, vocab].
      final logits = outputs[logitsSlot];
      final vocab = logits.shape.last;
      final values = logits.toFloat32();
      final rows = values.length ~/ vocab;
      if (vocab < 2 || rows < 1) {
        throw PipelineException('generate', 'Output ${logits.shape} is not a logits tensor');
      }
      final row = rows == 1 ? 0 : math.min(context.length - 1, rows - 1);
      final next = pickNextToken(
        Float32List.sublistView(values, row * vocab, (row + 1) * vocab),
        ids,
        options,
        _random,
      );
      if (next == options.eosTokenId) break;
      generated.add(next);
      ids.add(next);
      if (shouldStop != null && await shouldStop!()) break;
    }
    trace?.note('generate', 'Generated ${generated.length} tokens', {
      'prompt_tokens': text.promptIds.length,
      'first_ids': generated.take(20).toList(),
    });
    return (generated, outputs);
  }

  static bool _isEncoderDecoder(PostprocessBlockSpec block) =>
      block.stepNamed('generate')?.string('mode') == 'encoder_decoder';

  /// Greedy decoding for a model split into an encoder (the default entry
  /// point, already run) and a decoder signature that re-scores the whole
  /// token buffer on every call. Returns the generated token IDs, without the
  /// start tokens.
  Future<List<int>> _decodeFromEncoder(PostprocessBlockSpec block, Map<String, Tensor> named) async {
    final step = block.stepNamed('generate')!;
    final key = step.string('decoder_signature') ?? 'decode';
    final Object host = runtime;
    if (host is! MultiSignatureRuntime) {
      throw PipelineException('generate', 'This runtime cannot call model signatures (needed for encoder_decoder)');
    }
    if (!host.signatureKeys.contains(key)) {
      throw PipelineException('generate', "The model has no signature '$key'. Signatures: ${host.signatureKeys}");
    }
    final decoder = host.signature(key);
    final states = named[block.sourceTensors.first] ??
        (throw PipelineException('generate', "Encoder output '${block.sourceTensors.first}' was not produced"));
    final start = (step.params['decoder_start_token_ids'] as List?)?.map((v) => (v as num).toInt()).toList();
    if (start == null || start.isEmpty) {
      throw PipelineException('generate', 'encoder_decoder generation needs decoder_start_token_ids');
    }

    // Decoder inputs by what they are: token IDs (the only integer input),
    // an optional [.., L, L] causal mask, and the encoder output.
    final infos = decoder.inputs;
    final tokenSlot = infos.indexWhere((t) => t.dtype.isInteger);
    if (tokenSlot < 0) {
      throw PipelineException('generate', "Signature '$key' has no token input: $infos");
    }
    final length = infos[tokenSlot].shape.last;
    final maskSlot = infos.indexWhere((t) =>
        !t.dtype.isInteger &&
        t.shape.length >= 2 &&
        t.shape.last == length &&
        t.shape[t.shape.length - 2] == length &&
        t.shape.reduce((a, b) => a * b) == length * length);
    final stateSlots = [
      for (var i = 0; i < infos.length; i++)
        if (i != tokenSlot && i != maskSlot) i,
    ];
    if (stateSlots.length != 1) {
      throw PipelineException('generate', "Cannot tell which input of '$key' takes the encoder output: $infos");
    }
    if (start.length >= length) {
      throw PipelineException('generate', 'The decoder holds $length tokens but ${start.length} start tokens were given');
    }

    final eos = step.integer('eos_token_id') ?? assets.tokenizer?.eosId;
    final options = GenerationOptions(
      maxNewTokens: step.integer('max_new_tokens') ?? 128,
      temperature: step.number('temperature') ?? 1.0,
      doSample: step.flag('do_sample') ?? false,
      eosTokenId: eos,
      repetitionPenalty: step.number('repetition_penalty') ?? 1.3,
    );

    final feeds = List<Tensor?>.filled(infos.length, null);
    feeds[stateSlots.single] = states;
    if (maskSlot >= 0) {
      // Additive causal mask: 0 where a position may look, a large negative
      // number above the diagonal.
      final mask = Float32List(length * length);
      for (var row = 0; row < length; row++) {
        for (var column = row + 1; column < length; column++) {
          mask[row * length + column] = -1e9;
        }
      }
      feeds[maskSlot] = Tensor(List.of(infos[maskSlot].shape), DType.float32, mask);
    }

    final buffer = List<int>.filled(length, eos ?? assets.tokenizer?.padId ?? 0);
    buffer.setRange(0, start.length, start);
    final generated = <int>[];
    final limit = math.min(length, start.length + options.maxNewTokens);
    for (var position = start.length; position < limit; position++) {
      feeds[tokenSlot] = Tensor.ints(List.of(infos[tokenSlot].shape), buffer, infos[tokenSlot].dtype);
      final logits = (await decoder.run([for (final f in feeds) f!])).first;
      final vocab = logits.shape.last;
      final values = logits.toFloat32();
      final rows = values.length ~/ vocab;
      if (vocab < 2 || rows < 1) {
        throw PipelineException('generate', 'Decoder output ${logits.shape} is not a logits tensor');
      }
      // Row p scores the token that follows position p.
      final row = rows == 1 ? 0 : math.min(position - 1, rows - 1);
      final next = pickNextToken(
        Float32List.sublistView(values, row * vocab, (row + 1) * vocab),
        generated,
        options,
        _random,
      );
      if (next == eos) break;
      buffer[position] = next;
      generated.add(next);
      if (shouldStop != null && await shouldStop!()) break;
    }
    trace?.note('generate', "Decoded ${generated.length} tokens with signature '$key'", {
      'start_ids': start,
      'first_ids': generated.take(20).toList(),
    });
    return generated;
  }

  // --------------------------------------------------------------- outputs

  PipelineOutput _postprocess(
    PostprocessBlockSpec block,
    Map<String, Tensor> outputs, {
    List<int>? generated,
  }) {
    Tensor tensor(String name) =>
        outputs[name] ??
        (throw PipelineException(
          'postprocess',
          "Output tensor '$name' was not produced. Available: ${outputs.keys.toList()}",
        ));
    final source = tensor(block.sourceTensors.first);

    switch (block.interpretation) {
      case 'classification_logits' || 'classification_scores' || 'classification_probabilities':
        return _classification(block, source);
      case 'detection_boxes_scores_classes':
        return _detection(block, tensor);
      case 'segmentation_mask':
        final step = block.stepNamed('decode_segmentation_mask');
        return decodeSegmentation(
          source,
          numClasses: step?.integer('num_classes'),
          argmaxAxis: step?.integer('argmax_axis') ?? -1,
          colorMap: step?.string('color_map'),
          labels: _labels,
        );
      case 'text_generation' || 'image_to_text':
        return _text(block, source, generated);
      case 'speech_recognition':
        // Token IDs (Whisper-style models) or per-frame character scores (CTC).
        if (generated != null || block.stepNamed('decode_tokens') != null) {
          return _text(block, source, generated);
        }
        final step = block.stepNamed('ctc_decode') ?? const StepSpec('ctc_decode');
        final vocabulary = assets.vocabulary ?? _labels;
        if (vocabulary == null) {
          throw PipelineException('ctc_decode', 'No vocabulary loaded for CTC decoding');
        }
        final text = ctcGreedyDecode(
          source.toFloat32(),
          source.shape.last,
          vocabulary: vocabulary,
          blankId: step.integer('blank_id') ?? 0,
          wordDelimiter: step.string('word_delimiter') ?? '|',
        );
        return TextOutput(block.interpretation, text);
      case 'generated_image':
        final step = block.stepNamed('decode_image') ?? const StepSpec('decode_image');
        return ImageOutput(decodeImageTensor(
          source,
          channelFormat: step.string('channel_format') ?? 'HWC',
          valueRange: step.string('value_range') ?? '0_1',
        ));
      default:
        throw PipelineException('postprocess', "Unsupported interpretation '${block.interpretation}'");
    }
  }

  List<String>? get _labels => (assets.labels?.isNotEmpty ?? false) ? assets.labels : null;

  /// label_offset 0 is what schema 1.0.0 wrote for "unset", so only a
  /// non-zero offset is treated as explicit; otherwise it is auto-detected.
  static int? _labelOffset(StepSpec? mapLabels) {
    final offset = mapLabels?.integer('label_offset');
    return (offset == null || offset == 0) ? null : offset;
  }

  PipelineOutput _classification(PostprocessBlockSpec block, Tensor source) {
    var scores = source.toFloat32();
    // A graph that already ends in softmax must not be softmaxed again: that
    // flattens every confidence towards 1/N.
    final activation = block.stepNamed('apply_activation')?.string('function') ??
        (block.interpretation == 'classification_logits' ? 'softmax' : null);
    if (activation != null) {
      if (activation == 'softmax' && looksLikeProbabilities(scores)) {
        trace?.note('apply_activation', 'Output already sums to 1; softmax skipped');
      } else {
        scores = applyActivation(activation, scores);
      }
    }
    final mapLabels = block.stepNamed('map_labels');
    final top = topK(
      scores,
      labels: _labels,
      labelOffset: _labelOffset(mapLabels),
      k: mapLabels?.integer('top_k') ?? 5,
    );
    var sum = 0.0;
    for (final s in scores) {
      sum += s;
    }
    return ClassificationOutput(block.interpretation, top, numClasses: scores.length, scoreSum: sum);
  }

  PipelineOutput _detection(PostprocessBlockSpec block, Tensor Function(String) tensor) {
    final filter = block.stepNamed('filter_by_score');
    final nms = block.stepNamed('apply_nms');
    final mapLabels = block.stepNamed('map_labels');
    // Tensor roles come from the steps, in whatever order they are listed,
    // falling back to conventional tensor names.
    String? byName(String keyword) =>
        block.sourceTensors.where((t) => t.toLowerCase().contains(keyword)).firstOrNull;
    final boxName = block.stepNamed('decode_boxes')?.string('box_tensor') ?? nms?.string('box_tensor') ?? byName('box');
    final scoreName = filter?.string('score_tensor') ?? nms?.string('score_tensor') ?? byName('score');
    final className = mapLabels?.string('class_tensor') ?? byName('class');
    final countName = filter?.string('num_detections_tensor') ?? byName('num');
    if (boxName == null || scoreName == null) {
      throw PipelineException(
        'decode_boxes',
        "Detection block '${block.outputName}' needs a box tensor and a score tensor",
      );
    }

    // Either separate box / score / class tensors, or one fused tensor that
    // is split into them first (YOLO-style heads).
    final layout = block.stepNamed('decode_boxes')?.string('layout') ?? 'boxes';
    Float32List boxes;
    Float32List scores;
    Float32List? classes;
    int? numClasses;
    if (layout == 'boxes') {
      // Exporters disagree on axis order: boxes come as [1, N, 4] or
      // [1, 4, N], per-class scores as [1, N, C] or [1, C, N].
      boxes = rowMajor(tensor(boxName), rowWidth: 4);
      final boxCount = boxes.length ~/ 4;
      final scoreTensor = tensor(scoreName);
      final scoreDims = scoreTensor.shape.where((d) => d != 1).toList();
      classes = className == null ? null : tensor(className).toFloat32();
      if (classes == null && scoreDims.length == 2 && scoreDims.contains(boxCount)) {
        numClasses = scoreDims[0] == boxCount ? scoreDims[1] : scoreDims[0];
        scores = rowMajor(scoreTensor, rowWidth: numClasses);
      } else {
        scores = scoreTensor.toFloat32();
      }
    } else {
      final fused = splitFusedDetections(tensor(boxName), layout);
      boxes = fused.boxes;
      scores = fused.scores;
      classes = fused.classes;
      numClasses = fused.numClasses;
    }
    final activation = block.stepNamed('apply_activation')?.string('function');
    if (activation != null) {
      scores = numClasses != null && activation == 'softmax'
          ? _rowwise(scores, numClasses, softmax)
          : applyActivation(activation, scores);
    }

    // Pixel-space boxes are relative to the image the model saw.
    ImageGeometry? geometry;
    for (final (i, declared) in spec.inputs.indexed) {
      if (spec.blockForInput(declared.name)?.expectsType != 'image') continue;
      final shape = runtime.inputs[_inputSlots[i]].shape;
      if (shape.length == 4) geometry = ImageGeometry.fromShape(shape);
      break;
    }

    // Whether an exporter emits normalized or pixel coordinates is not
    // something a model card says, but the values themselves do.
    var format = block.coordinateFormat ?? 'normalized_ymin_xmin_ymax_xmax';
    final detected = detectCoordinateSpace(boxes);
    if (detected != null && geometry != null && !format.startsWith('${detected}_')) {
      final corrected = '${detected}_${format.substring(format.indexOf('_') + 1)}';
      trace?.note('decode_boxes', "Box values look $detected; using '$corrected' instead of '$format'");
      format = corrected;
    }

    var detections = decodeDetections(
      boxes: boxes,
      scores: scores,
      classes: classes,
      numClasses: numClasses,
      count: countName == null ? null : tensor(countName).toFloat32().first.round(),
      threshold: filter?.number('threshold') ?? nms?.number('score_threshold') ?? 0.5,
      coordinateFormat: format,
      labels: _labels,
      labelOffset: _labelOffset(mapLabels),
      inputWidth: geometry?.width,
      inputHeight: geometry?.height,
    );
    if (nms != null) {
      detections = nonMaxSuppression(detections, iouThreshold: nms.number('iou_threshold') ?? 0.5);
    }
    return DetectionOutput(detections);
  }

  static Float32List _rowwise(Float32List values, int width, Float32List Function(Float32List) fn) {
    final out = Float32List(values.length);
    for (var start = 0; start + width <= values.length; start += width) {
      out.setRange(start, start + width, fn(Float32List.sublistView(values, start, start + width)));
    }
    return out;
  }

  PipelineOutput _text(PostprocessBlockSpec block, Tensor source, List<int>? generated) {
    final tokenizer = assets.tokenizer;
    if (tokenizer == null) {
      throw PipelineException('decode_tokens', 'No tokenizer loaded');
    }
    var ids = generated ?? _tokenIds(source);
    if (generated == null) {
      // A single-pass model fills the rest of its fixed-length output after
      // the end-of-sequence token with padding or noise.
      final eos = tokenizer.eosId;
      final end = eos == null ? -1 : ids.indexOf(eos);
      if (end >= 0) ids = ids.sublist(0, end);
    }
    final skipSpecial = block.stepNamed('decode_tokens')?.flag('skip_special_tokens') ?? true;
    var text = tokenizer.decode(ids, skipSpecialTokens: skipSpecial);
    if (block.interpretation == 'speech_recognition') {
      // Whisper's timestamp and language markers (<|0.00|>, <|en|>) are
      // ordinary vocabulary entries, so the tokenizer does not drop them.
      if (skipSpecial) text = text.replaceAll(_controlToken, '');
      text = text.trim();
    }
    return TextOutput(block.interpretation, text, tokenIds: ids);
  }

  static final _controlToken = RegExp(r'<\|[^|<>]*\|>');

  /// Token IDs from a single-pass output: either IDs directly, or
  /// [1, sequence, vocab] logits that still need an argmax.
  static List<int> _tokenIds(Tensor tensor) {
    final shape = tensor.shape;
    final isLogits = tensor.dtype == DType.float32 &&
        shape.last > 1 &&
        (shape.length >= 3 || (shape.length == 2 && shape.first > 1));
    return isLogits ? argmaxRows(tensor.toFloat32(), shape.last) : tensor.toIntList();
  }
}

/// The decoded audio input, cut into model-sized windows on demand.
class _AudioInput {
  final int slot;

  /// Mono samples at [sampleRate], the whole recording.
  final Float32List samples;
  final int sampleRate;

  /// Samples the model takes per call.
  final int windowLength;
  final Tensor Function(Float32List window) toTensor;

  _AudioInput({
    required this.slot,
    required this.samples,
    required this.sampleRate,
    required this.windowLength,
    required this.toTensor,
  });

  late final List<(int, int)> windows = audioWindows(samples, windowLength, sampleRate: sampleRate);

  Tensor tensor(int window) =>
      toTensor(audioWindow(samples, windows[window].$1, windows[window].$2, windowLength));
}

/// The tokenized text input, kept so the generate loop and derived inputs
/// (attention mask, token types) can be rebuilt for each model call.
class _TextInput {
  final int slot;
  final List<int> promptIds;

  /// Length inputs are right-padded to, or null to feed the exact length.
  final int? paddedLength;
  final int maxLength;
  final int padId;
  final DType dtype;
  final int rank;

  /// Model input slot -> 'mask' | 'zeros' for inputs derived from this one.
  final Map<int, String> derived = {};

  _TextInput({
    required this.slot,
    required this.promptIds,
    required this.paddedLength,
    required this.maxLength,
    required this.padId,
    required this.dtype,
    required this.rank,
  });

  List<int> _shape(int length) => rank <= 1 ? [length] : [...List.filled(rank - 1, 1), length];

  /// Right-padded: with causal attention, padding after the real tokens
  /// cannot influence them, whereas left-padding with a real token would.
  Tensor tensor(List<int> ids) {
    final length = paddedLength ?? ids.length;
    return Tensor.ints(
      _shape(length),
      [...ids, ...List.filled(math.max(0, length - ids.length), padId)],
      dtype,
    );
  }

  static String? derivedRole(TensorInfo info) {
    if (!info.dtype.isInteger) return null;
    final name = info.name.toLowerCase();
    if (name.contains('mask')) return 'mask';
    if (name.contains('type') || name.contains('segment')) return 'zeros';
    return null;
  }

  Tensor derivedTensor(String role, int realTokens, TensorInfo info) {
    final length = paddedLength ?? realTokens;
    return Tensor.ints(
      _shape(length),
      [for (var i = 0; i < length; i++) role == 'mask' && i < realTokens ? 1 : 0],
      info.dtype,
    );
  }
}
