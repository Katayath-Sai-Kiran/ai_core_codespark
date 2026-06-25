/// ai_core_codespark — shared foundation for on-device semantic AI in Flutter.
///
/// The public surface every codespark_* feature package builds on. Most apps
/// only need [CodesparkEngine] plus [VectorStore] and [Similarity].
library;

// High-level facade — start here.
export 'src/codespark_engine.dart';

// Exceptions (catch `CodesparkException` for the whole family).
export 'src/exceptions.dart';

// Model management.
export 'src/model/model_config.dart';
export 'src/model/model_manager.dart'
    show ModelManager, LoadedModel, ProgressCallback;

// Embedding internals (for advanced use / custom pipelines).
export 'src/embedder/embedder.dart';
export 'src/embedder/pooling.dart';
export 'src/runtime/embedder_isolate.dart';

// Tokenizer (exposed for parity testing and custom models).
export 'src/tokenizer/bert_tokenizer.dart';
export 'src/tokenizer/encoding.dart';

// Ranking + storage.
export 'src/similarity/similarity.dart';
export 'src/store/vector_store.dart';
