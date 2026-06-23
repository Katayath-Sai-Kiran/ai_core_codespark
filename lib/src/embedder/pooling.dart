import 'dart:math' as math;
import 'dart:typed_data';

/// How to collapse a model's per-token output `[seq, hidden]` into one
/// sentence vector `[hidden]`.
enum PoolingStrategy {
  /// Average of token vectors weighted by attention mask. Correct default for
  /// sentence-transformers models (MiniLM, E5, etc.).
  mean,

  /// Take the `[CLS]` token vector (index 0). Used by some classification heads.
  cls,

  /// Element-wise max over tokens.
  max,
}

/// Pooling + L2 normalization. Operates on the raw `last_hidden_state`.
class Pooling {
  const Pooling._();

  /// [tokenEmbeddings] is `[seqLen][hidden]`. [attentionMask] is `[seqLen]`
  /// (1 real, 0 pad). Returns a `[hidden]` vector.
  static Float32List pool(
    List<List<double>> tokenEmbeddings,
    Int64List attentionMask,
    PoolingStrategy strategy,
  ) {
    if (tokenEmbeddings.isEmpty) return Float32List(0);
    final hidden = tokenEmbeddings.first.length;
    final out = Float32List(hidden);

    switch (strategy) {
      case PoolingStrategy.cls:
        for (var j = 0; j < hidden; j++) {
          out[j] = tokenEmbeddings.first[j];
        }
        break;

      case PoolingStrategy.mean:
        var count = 0.0;
        for (var i = 0; i < tokenEmbeddings.length; i++) {
          if (attentionMask[i] == 0) continue;
          count += 1;
          final row = tokenEmbeddings[i];
          for (var j = 0; j < hidden; j++) {
            out[j] += row[j];
          }
        }
        final denom = count == 0 ? 1.0 : count;
        for (var j = 0; j < hidden; j++) {
          out[j] /= denom;
        }
        break;

      case PoolingStrategy.max:
        for (var j = 0; j < hidden; j++) {
          out[j] = -double.infinity;
        }
        for (var i = 0; i < tokenEmbeddings.length; i++) {
          if (attentionMask[i] == 0) continue;
          final row = tokenEmbeddings[i];
          for (var j = 0; j < hidden; j++) {
            if (row[j] > out[j]) out[j] = row[j];
          }
        }
        break;
    }
    return out;
  }

  /// In-place L2 normalization so cosine similarity reduces to a dot product.
  /// Cosine-based search assumes vectors are normalized — do not skip this.
  static Float32List l2Normalize(Float32List v) {
    var sum = 0.0;
    for (final x in v) {
      sum += x * x;
    }
    final norm = math.sqrt(sum);
    if (norm > 0) {
      for (var i = 0; i < v.length; i++) {
        v[i] /= norm;
      }
    }
    return v;
  }
}
