import 'dart:async';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:onnxruntime/onnxruntime.dart';

import '../embedder/embedder.dart';
import '../embedder/pooling.dart';
import '../tokenizer/bert_tokenizer.dart';

/// Runs an [Embedder] on a dedicated long-lived isolate so transformer
/// inference never blocks the UI thread.
///
/// Inference is CPU-bound and can take tens of milliseconds per sentence;
/// doing it on the main isolate drops frames. Spin this up once, reuse it.
///
/// Note: ONNX Runtime here is FFI-backed, which works in background isolates on
/// native platforms. On Flutter Web there are no isolates with shared FFI — the
/// web path must call [Embedder] directly (or use web workers). The facade
/// chooses the right path per platform.
class EmbedderIsolate {
  Isolate? _isolate;
  SendPort? _commands;
  final ReceivePort _responses = ReceivePort();
  final _ready = Completer<void>();
  final _pending = <int, Completer<List<Float32List>>>{};
  int _nextId = 0;
  late final StreamSubscription _sub;

  /// Boots the worker with everything it needs to construct the embedder
  /// in-isolate (the [OrtSession] cannot be moved across isolates, so the
  /// isolate builds its own from [modelBytes]).
  Future<void> start({
    required Uint8List modelBytes,
    required String vocabText,
    bool doLowerCase = true,
    int maxLength = 256,
    PoolingStrategy pooling = PoolingStrategy.mean,
    bool normalize = true,
  }) async {
    _sub = _responses.listen(_onResponse);
    final init = _InitMessage(
      sendPort: _responses.sendPort,
      modelBytes: modelBytes,
      vocabText: vocabText,
      doLowerCase: doLowerCase,
      maxLength: maxLength,
      pooling: pooling,
      normalize: normalize,
    );
    _isolate = await Isolate.spawn(_workerMain, init);
    return _ready.future;
  }

  void _onResponse(dynamic msg) {
    if (msg is SendPort) {
      _commands = msg;
      _ready.complete();
      return;
    }
    if (msg is _ResultMessage) {
      final c = _pending.remove(msg.id);
      if (c == null) return;
      if (msg.error != null) {
        c.completeError(StateError(msg.error!));
      } else {
        c.complete(msg.vectors!);
      }
    }
  }

  /// Embeds a batch on the worker isolate.
  Future<List<Float32List>> embedBatch(List<String> texts) {
    final cmds = _commands;
    if (cmds == null) {
      throw StateError('EmbedderIsolate not started.');
    }
    final id = _nextId++;
    final c = Completer<List<Float32List>>();
    _pending[id] = c;
    cmds.send(_RequestMessage(id, texts));
    return c.future;
  }

  Future<Float32List> embed(String text) async =>
      (await embedBatch([text])).first;

  Future<void> dispose() async {
    _commands?.send(_kShutdown);
    await _sub.cancel();
    _responses.close();
    _isolate?.kill(priority: Isolate.immediate);
    _isolate = null;
  }

  // --- Worker entrypoint (runs on the spawned isolate) -------------------

  static void _workerMain(_InitMessage init) {
    OrtEnv.instance.init();
    final tokenizer = BertTokenizer.fromVocabString(
      init.vocabText,
      doLowerCase: init.doLowerCase,
      maxLength: init.maxLength,
    );
    final embedder = Embedder(
      tokenizer: tokenizer,
      pooling: init.pooling,
      normalize: init.normalize,
    )..loadFromBytes(init.modelBytes);

    final commandPort = ReceivePort();
    init.sendPort.send(commandPort.sendPort);

    commandPort.listen((msg) {
      if (msg == _kShutdown) {
        embedder.dispose();
        commandPort.close();
        OrtEnv.instance.release();
        return;
      }
      if (msg is _RequestMessage) {
        try {
          final vectors = embedder.embedBatch(msg.texts);
          init.sendPort.send(_ResultMessage(id: msg.id, vectors: vectors));
        } catch (e) {
          init.sendPort.send(_ResultMessage(id: msg.id, error: e.toString()));
        }
      }
    });
  }
}

const _kShutdown = 'shutdown';

class _InitMessage {
  final SendPort sendPort;
  final Uint8List modelBytes;
  final String vocabText;
  final bool doLowerCase;
  final int maxLength;
  final PoolingStrategy pooling;
  final bool normalize;
  const _InitMessage({
    required this.sendPort,
    required this.modelBytes,
    required this.vocabText,
    required this.doLowerCase,
    required this.maxLength,
    required this.pooling,
    required this.normalize,
  });
}

class _RequestMessage {
  final int id;
  final List<String> texts;
  const _RequestMessage(this.id, this.texts);
}

class _ResultMessage {
  final int id;
  final List<Float32List>? vectors;
  final String? error;
  const _ResultMessage({required this.id, this.vectors, this.error});
}
