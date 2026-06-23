import 'dart:typed_data';

import 'package:onnxruntime/onnxruntime.dart';

import '../tokenizer/bert_tokenizer.dart';
import 'pooling.dart';

/// Wraps a single ONNX embedding model: tokenize → run session → pool →
/// normalize → `Float32List` sentence vector.
///
/// One [Embedder] owns one [OrtSession]. It is NOT cheap to create (it parses
/// the model graph), so create it once and reuse it. For UI responsiveness run
/// it behind [EmbedderIsolate] rather than calling [embed] on the main thread.
class Embedder {
  final BertTokenizer tokenizer;
  final PoolingStrategy pooling;
  final bool normalize;

  /// Names of the graph inputs the model expects. Most BERT exports use these;
  /// override if a particular export differs (check with Netron).
  final String inputIdsName;
  final String attentionMaskName;
  final String? tokenTypeIdsName;

  OrtSession? _session;
  bool get isInitialized => _session != null;

  Embedder({
    required this.tokenizer,
    this.pooling = PoolingStrategy.mean,
    this.normalize = true,
    this.inputIdsName = 'input_ids',
    this.attentionMaskName = 'attention_mask',
    this.tokenTypeIdsName = 'token_type_ids',
  });

  /// Loads the model graph from raw bytes (as returned by [ModelManager]).
  /// Call `OrtEnv.instance.init()` once at app start before the first embedder.
  void loadFromBytes(Uint8List modelBytes, {int? intraOpThreads}) {
    final opts = OrtSessionOptions();
    if (intraOpThreads != null) {
      opts.setIntraOpNumThreads(intraOpThreads);
    }
    _session = OrtSession.fromBuffer(modelBytes, opts);
  }

  /// Embeds a single string.
  Float32List embed(String text) => embedBatch([text]).first;

  /// Embeds a batch in one session run. More efficient than looping [embed].
  List<Float32List> embedBatch(List<String> texts) {
    final session = _session;
    if (session == null) {
      throw StateError('Embedder not initialized. Call loadFromBytes() first.');
    }
    if (texts.isEmpty) return [];

    final encodings = tokenizer.encodeBatch(texts);
    final batch = encodings.length;
    final seq = encodings.first.length;

    final inputIds = Int64List(batch * seq);
    final mask = Int64List(batch * seq);
    final typeIds = Int64List(batch * seq);
    for (var b = 0; b < batch; b++) {
      final e = encodings[b];
      for (var s = 0; s < seq; s++) {
        final idx = b * seq + s;
        inputIds[idx] = e.inputIds[s];
        mask[idx] = e.attentionMask[s];
        typeIds[idx] = e.tokenTypeIds[s];
      }
    }

    final shape = [batch, seq];
    final inputs = <String, OrtValue>{
      inputIdsName: OrtValueTensor.createTensorWithDataList(inputIds, shape),
      attentionMaskName: OrtValueTensor.createTensorWithDataList(mask, shape),
    };
    if (tokenTypeIdsName != null) {
      inputs[tokenTypeIdsName!] =
          OrtValueTensor.createTensorWithDataList(typeIds, shape);
    }

    final runOptions = OrtRunOptions();
    List<OrtValue?>? outputs;
    try {
      outputs = session.run(runOptions, inputs);
      // last_hidden_state: [batch, seq, hidden] as nested Lists.
      final raw = outputs.first?.value as List;
      final result = <Float32List>[];
      for (var b = 0; b < batch; b++) {
        final tokenEmb = (raw[b] as List)
            .map<List<double>>((row) =>
                (row as List).map((v) => (v as num).toDouble()).toList())
            .toList();
        final vec = Pooling.pool(tokenEmb, encodings[b].attentionMask, pooling);
        if (normalize) Pooling.l2Normalize(vec);
        result.add(vec);
      }
      return result;
    } finally {
      // Release native tensors to avoid leaks.
      for (final v in inputs.values) {
        v.release();
      }
      outputs?.forEach((o) => o?.release());
      runOptions.release();
    }
  }

  /// For models that already emit a pooled `sentence_embedding` output, this
  /// path skips manual pooling. (Wire up when you confirm the export shape.)
  // VERIFY: only use if Netron shows a 2-D [batch, hidden] output.

  void dispose() {
    _session?.release();
    _session = null;
  }
}
