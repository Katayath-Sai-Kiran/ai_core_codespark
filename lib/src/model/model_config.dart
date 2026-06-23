/// Describes one downloadable model: where to get it, how to verify it, and the
/// tokenizer/pooling settings it needs. Feature packages ship a const instance
/// of this for their default model.
class ModelConfig {
  /// Stable identifier, used as the cache subdirectory name.
  final String id;

  /// Human-readable name for logs/UI.
  final String name;

  /// URL of the `.onnx` model file.
  final String modelUrl;

  /// SHA-256 of the model file, lower-case hex. Downloads that don't match are
  /// rejected and deleted. NEVER ship without this — it's your integrity gate.
  final String modelSha256;

  /// URL of the `vocab.txt` for the tokenizer.
  final String vocabUrl;

  /// SHA-256 of the vocab file.
  final String vocabSha256;

  /// Embedding dimensionality (e.g. 384 for MiniLM-L6 / E5-small).
  final int dimension;

  /// Whether the tokenizer should lower-case + strip accents (true for
  /// uncased models like MiniLM, false for cased models).
  final bool doLowerCase;

  /// Max sequence length to tokenize to.
  final int maxLength;

  /// Approximate download size in bytes, for progress UI / disclosure.
  final int approxBytes;

  const ModelConfig({
    required this.id,
    required this.name,
    required this.modelUrl,
    required this.modelSha256,
    required this.vocabUrl,
    required this.vocabSha256,
    required this.dimension,
    this.doLowerCase = true,
    this.maxLength = 256,
    this.approxBytes = 0,
  });
}

/// Built-in catalog. URLs/hashes are placeholders — point these at your own CDN
/// (or a pinned HuggingFace revision) and fill in real SHA-256 values.
class ModelCatalog {
  ModelCatalog._();

  // Pinned to immutable HuggingFace commits. int8 model from the Xenova ONNX
  // export; vocab from the canonical sentence-transformers repo. SHA-256
  // verified locally; int8↔fp32 cosine parity ~0.99 (see scratchpad probes).
  // Tokenizer parity vs HF fast tokenizer is covered by tokenizer_parity_test.
  static const miniLmL6V2 = ModelConfig(
    id: 'all-minilm-l6-v2-int8',
    name: 'all-MiniLM-L6-v2 (int8)',
    modelUrl: 'https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/'
        '751bff37182d3f1213fa05d7196b954e230abad9/onnx/model_quantized.onnx',
    modelSha256:
        'afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1',
    vocabUrl: 'https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/'
        'resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/vocab.txt',
    vocabSha256:
        '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3',
    dimension: 384,
    doLowerCase: true,
    maxLength: 256,
    approxBytes: 22972370,
  );
}
