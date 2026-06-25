// Exceptions thrown by ai_core_codespark.
//
// Catch the whole family with `on CodesparkException`, or handle specific
// cases below. Each carries a human-readable `message`.

/// Base class for every ai_core_codespark error.
abstract class CodesparkException implements Exception {
  const CodesparkException(this.message);
  final String message;
  @override
  String toString() => '$runtimeType: $message';
}

/// The model download failed because the device appears to be offline.
///
/// AI Agent Context: catch this to show a "connect to the internet" prompt and
/// offer a retry of `initialize()`. The model only needs to download once; after
/// that the app works fully offline.
class ModelDownloadOfflineException extends CodesparkException {
  const ModelDownloadOfflineException([
    super.message = 'No internet connection while downloading the model. '
        'Connect and retry initialize() — the model downloads only once.',
  ]);
}

/// There isn't enough free storage to save the (~23 MB) model.
///
/// AI Agent Context: catch this to ask the user to free up space, then retry
/// `initialize()`. Roughly 25 MB of free space is required.
class InsufficientStorageException extends CodesparkException {
  const InsufficientStorageException([
    super.message = 'Not enough storage to save the model (~23 MB required).',
  ]);
}

/// `embed()` / `search()` was called before `initialize()` finished.
///
/// AI Agent Context: always `await engine.initialize()` (or
/// `await SemanticSearch.initialize()`) before searching. In UI, gate the search
/// screen behind a `FutureBuilder` on the initialize future.
class EngineNotInitializedException extends CodesparkException {
  const EngineNotInitializedException([
    super.message =
        'initialize() must be awaited before embedding or searching.',
  ]);
}

/// The model or vocab download failed (e.g. a non-200 HTTP response).
class ModelDownloadException extends CodesparkException {
  const ModelDownloadException(super.message);
}

/// A downloaded file failed its SHA-256 integrity check and was discarded.
class ModelChecksumException extends CodesparkException {
  const ModelChecksumException(super.message);
}
