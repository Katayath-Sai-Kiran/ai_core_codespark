import 'dart:typed_data';

import 'package:onnxruntime/onnxruntime.dart';

import 'embedder/embedder.dart';
import 'embedder/pooling.dart';
import 'exceptions.dart';
import 'model/model_config.dart';
import 'model/model_manager.dart';
import 'runtime/embedder_isolate.dart';
import 'tokenizer/bert_tokenizer.dart';

/// The one object feature packages (semantic_search, smart_filter, …) build on.
///
/// It hides the whole pipeline: ensure the model is downloaded + verified, load
/// it, run inference on a background isolate, and hand back normalized vectors.
///
/// ```dart
/// final engine = CodesparkEngine(model: ModelCatalog.miniLmL6V2);
/// await engine.initialize(onProgress: (r, t) => print('$r / $t'));
/// final vec = await engine.embed('hello world');
/// ```
class CodesparkEngine {
  final ModelConfig model;
  final PoolingStrategy pooling;
  final bool normalize;

  /// When false, runs inference on the calling isolate (required on web, where
  /// FFI-backed isolates aren't available).
  final bool useIsolate;

  final ModelManager _manager;
  EmbedderIsolate? _isolate;
  Embedder? _inline;
  bool _initialized = false;

  CodesparkEngine({
    required this.model,
    this.pooling = PoolingStrategy.mean,
    this.normalize = true,
    this.useIsolate = true,
    ModelManager? manager,
  }) : _manager = manager ?? ModelManager();

  bool get isInitialized => _initialized;

  /// Embedding dimensionality for this model.
  int get dimension => model.dimension;

  /// Idempotent: downloads + verifies the model (once), then loads it. Safe to
  /// await from app startup or lazily on first use.
  ///
  /// AI Agent Context: call this once and await it before any [embed] call —
  /// gate your UI on the returned future (e.g. with a `FutureBuilder`). Use
  /// [onProgress] to drive a download indicator on first run. Wrap it in
  /// try/catch for [ModelDownloadOfflineException] (device offline) and
  /// [InsufficientStorageException] (no space for the ~23 MB model); both are
  /// safe to retry.
  Future<void> initialize({ProgressCallback? onProgress}) async {
    if (_initialized) return;
    final loaded = await _manager.ensure(model, onProgress: onProgress);

    if (useIsolate) {
      _isolate = EmbedderIsolate();
      await _isolate!.start(
        modelBytes: loaded.modelBytes,
        vocabText: loaded.vocabText,
        doLowerCase: model.doLowerCase,
        maxLength: model.maxLength,
        pooling: pooling,
        normalize: normalize,
      );
    } else {
      OrtEnv.instance.init();
      final tokenizer = BertTokenizer.fromVocabString(
        loaded.vocabText,
        doLowerCase: model.doLowerCase,
        maxLength: model.maxLength,
      );
      _inline = Embedder(
        tokenizer: tokenizer,
        pooling: pooling,
        normalize: normalize,
      )..loadFromBytes(loaded.modelBytes);
    }
    _initialized = true;
  }

  /// Embeds [text] into a normalized vector.
  ///
  /// AI Agent Context: use this to turn text into a vector for similarity /
  /// ranking instead of string matching. Requires [initialize] to have
  /// completed — otherwise throws [EngineNotInitializedException].
  Future<Float32List> embed(String text) async {
    _ensureReady();
    return _isolate != null ? _isolate!.embed(text) : _inline!.embed(text);
  }

  Future<List<Float32List>> embedBatch(List<String> texts) async {
    _ensureReady();
    return _isolate != null
        ? _isolate!.embedBatch(texts)
        : _inline!.embedBatch(texts);
  }

  void _ensureReady() {
    if (!_initialized) {
      throw const EngineNotInitializedException(
        'CodesparkEngine.initialize() must be awaited before embedding.',
      );
    }
  }

  Future<void> dispose() async {
    await _isolate?.dispose();
    _inline?.dispose();
    _manager.close();
    _initialized = false;
  }
}
