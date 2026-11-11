/// Runs a [PipelineEngine] in a background isolate.
///
/// Everything a pipeline does — decoding and resizing the image, tokenizing,
/// the model call, the generation loop, building the mask — happens off the
/// caller's isolate, so a Flutter UI never janks while a model runs.
///
/// Kept out of `jacana_pipeline.dart` because it needs `dart:isolate`, which
/// does not exist on the web.
library;

import 'dart:async';
import 'dart:convert';
import 'dart:isolate';
import 'dart:math' as math;

import 'jacana_pipeline.dart';

/// Everything the worker needs to build its engine. Must be sendable to
/// another isolate: [openRuntime] should be a top-level function or a closure
/// over plain data (a file path, model bytes).
class PipelineWorkerSetup {
  /// The decoded pipeline config.
  final Map<String, dynamic> config;
  final List<String>? labels;

  /// Content of tokenizer.json, parsed in the worker.
  final String? tokenizerJson;

  /// Content of a BERT vocab.txt, used when there is no tokenizer.json.
  final String? vocabTxt;

  /// CTC vocabulary, index = token ID.
  final List<String>? vocabulary;

  /// Opens the model. Runs inside the worker isolate, which then owns it.
  final FutureOr<TensorRuntime> Function() openRuntime;
  final int? seed;

  const PipelineWorkerSetup({
    required this.config,
    required this.openRuntime,
    this.labels,
    this.tokenizerJson,
    this.vocabTxt,
    this.vocabulary,
    this.seed,
  });
}

/// A pipeline engine living in its own isolate.
class PipelineWorker {
  final Isolate _isolate;
  final SendPort _commands;
  final ReceivePort _replies;
  final Map<int, Completer<Map<String, PipelineOutput>>> _pending = {};
  var _nextId = 0;
  var _closed = false;

  /// The model's real input and output tensors.
  final List<TensorInfo> inputs;
  final List<TensorInfo> outputs;

  PipelineWorker._(this._isolate, this._commands, this._replies, this.inputs, this.outputs) {
    _replies.listen(_onReply);
  }

  /// Starts the isolate, loads the model and builds the engine. Throws the
  /// [PipelineException] (bad config, missing tokenizer) or load error that
  /// stopped it.
  static Future<PipelineWorker> spawn(PipelineWorkerSetup setup) async {
    final replies = ReceivePort();
    final ready = Completer<List<Object?>>();
    late final StreamSubscription<Object?> subscription;
    subscription = replies.listen((message) {
      subscription.cancel();
      ready.complete(message as List<Object?>);
    });
    final isolate = await Isolate.spawn(_main, (replies.sendPort, setup), debugName: 'jacana-pipeline');
    final first = await ready.future;
    if (first[0] != 'ready') {
      replies.close();
      isolate.kill();
      throw _error(first);
    }
    // A broadcast-free ReceivePort can only be listened to once, so hand the
    // remaining traffic to a fresh port.
    replies.close();
    final traffic = ReceivePort();
    (first[1] as SendPort).send(['attach', traffic.sendPort]);
    return PipelineWorker._(
      isolate,
      first[1] as SendPort,
      traffic,
      (first[2] as List).cast<TensorInfo>(),
      (first[3] as List).cast<TensorInfo>(),
    );
  }

  static Object _error(List<Object?> message) => message[1] == null
      ? StateError('${message[2]}')
      : PipelineException(message[1] as String, message[2] as String);

  void _onReply(Object? message) {
    final reply = message as List<Object?>;
    final completer = _pending.remove(reply[1] as int);
    if (completer == null) return;
    if (reply[0] == 'result') {
      completer.complete((reply[2] as Map).cast<String, PipelineOutput>());
    } else {
      completer.completeError(_error(['error', reply[2], reply[3]]));
    }
  }

  /// Runs the pipeline; see [PipelineEngine.run] for the accepted inputs.
  Future<Map<String, PipelineOutput>> run(Map<String, Object?> inputs) {
    if (_closed) throw StateError('The pipeline worker has been closed');
    final id = _nextId++;
    final completer = Completer<Map<String, PipelineOutput>>();
    _pending[id] = completer;
    _commands.send(['run', id, inputs]);
    return completer.future;
  }

  /// Asks a running text generation to stop after the current token. The
  /// pending [run] then completes with the text generated so far.
  void cancelGeneration() {
    if (!_closed) _commands.send(['cancel']);
  }

  /// Stops the worker and releases the model. Runs still in flight fail.
  Future<void> close() async {
    if (_closed) return;
    _closed = true;
    _commands.send(['cancel']);
    _commands.send(['close']);
    final exited = ReceivePort();
    _isolate.addOnExitListener(exited.sendPort);
    // A model call cannot be interrupted; do not wait on a long one forever.
    await exited.first.timeout(const Duration(seconds: 5), onTimeout: () {
      _isolate.kill(priority: Isolate.immediate);
      return null;
    });
    exited.close();
    _replies.close();
    for (final completer in _pending.values) {
      completer.completeError(StateError('The pipeline worker was closed'));
    }
    _pending.clear();
  }
}

Future<void> _main((SendPort, PipelineWorkerSetup) args) async {
  final (boot, setup) = args;
  final commands = ReceivePort();
  var cancelled = false;
  TensorRuntime? runtime;
  final PipelineEngine engine;
  try {
    runtime = await setup.openRuntime();
    final TextTokenizer? tokenizer = setup.tokenizerJson != null
        ? Tokenizer.fromTokenizerJson(jsonDecode(setup.tokenizerJson!) as Map<String, dynamic>)
        : (setup.vocabTxt != null ? Tokenizer.fromVocabTxt(setup.vocabTxt!) : null);
    engine = PipelineEngine(
      spec: PipelineSpec.fromJson(setup.config),
      runtime: runtime,
      assets: PipelineAssets(labels: setup.labels, tokenizer: tokenizer, vocabulary: setup.vocabulary),
      random: setup.seed == null ? null : math.Random(setup.seed),
      // Yield to the event loop so a 'cancel' message can arrive mid-generation.
      shouldStop: () async {
        await Future<void>.delayed(Duration.zero);
        return cancelled;
      },
    );
  } on PipelineException catch (e) {
    runtime?.close();
    boot.send(['error', e.step, e.message]);
    return;
  } on Object catch (e) {
    runtime?.close();
    boot.send(['error', null, '$e']);
    return;
  }
  boot.send(['ready', commands.sendPort, runtime.inputs, runtime.outputs]);

  // Commands are handled as they arrive (not one after another), so a
  // 'cancel' is seen while a run is still generating; runs themselves are
  // queued and execute one at a time.
  final liveRuntime = runtime;
  late SendPort replies;
  var queue = Future<void>.value();
  commands.listen((message) {
    final command = message as List<Object?>;
    switch (command[0]) {
      case 'attach':
        replies = command[1] as SendPort;
      case 'cancel':
        cancelled = true;
      case 'close':
        commands.close();
        queue.whenComplete(liveRuntime.close);
      case 'run':
        final id = command[1] as int;
        final inputs = (command[2] as Map).cast<String, Object?>();
        queue = queue.then((_) async {
          cancelled = false;
          try {
            replies.send(['result', id, await engine.run(inputs)]);
          } on PipelineException catch (e) {
            replies.send(['error', id, e.step, e.message]);
          } on Object catch (e) {
            replies.send(['error', id, null, '$e']);
          }
        });
    }
  });
}
