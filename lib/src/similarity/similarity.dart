import 'dart:math' as math;
import 'dart:typed_data';

/// A scored hit: the index into the original corpus plus its similarity.
class ScoredIndex {
  final int index;
  final double score;
  const ScoredIndex(this.index, this.score);

  @override
  String toString() => 'ScoredIndex($index, ${score.toStringAsFixed(4)})';
}

/// Vector math for ranking. All `topK`/MMR helpers assume vectors are L2
/// normalized (see [Pooling.l2Normalize]); for normalized vectors cosine and
/// dot product are identical, so we use dot for speed.
class Similarity {
  const Similarity._();

  /// Dot product. For normalized vectors this equals cosine similarity.
  static double dot(Float32List a, Float32List b) {
    assert(
        a.length == b.length, 'dimension mismatch: ${a.length} vs ${b.length}');
    var sum = 0.0;
    for (var i = 0; i < a.length; i++) {
      sum += a[i] * b[i];
    }
    return sum;
  }

  /// Cosine similarity that does NOT assume normalization (safe but slower).
  static double cosine(Float32List a, Float32List b) {
    var dot = 0.0, na = 0.0, nb = 0.0;
    for (var i = 0; i < a.length; i++) {
      dot += a[i] * b[i];
      na += a[i] * a[i];
      nb += b[i] * b[i];
    }
    final denom = math.sqrt(na) * math.sqrt(nb);
    return denom == 0 ? 0.0 : dot / denom;
  }

  /// Top-[k] most similar corpus vectors to [query], optionally filtered by a
  /// minimum score [threshold]. Assumes normalized vectors (uses [dot]).
  static List<ScoredIndex> topK(
    Float32List query,
    List<Float32List> corpus, {
    int k = 10,
    double? threshold,
  }) {
    final scored = <ScoredIndex>[];
    for (var i = 0; i < corpus.length; i++) {
      final s = dot(query, corpus[i]);
      if (threshold == null || s >= threshold) {
        scored.add(ScoredIndex(i, s));
      }
    }
    scored.sort((a, b) => b.score.compareTo(a.score));
    return scored.length > k ? scored.sublist(0, k) : scored;
  }

  /// Maximal Marginal Relevance: re-ranks for relevance *and* diversity, so
  /// near-duplicate results don't crowd out the top-k. [lambda] in `0..1` trades
  /// relevance (1.0) against diversity (0.0). Used by recommendation/search.
  static List<ScoredIndex> mmr(
    Float32List query,
    List<Float32List> corpus, {
    int k = 10,
    double lambda = 0.5,
  }) {
    final n = corpus.length;
    final relevance = [for (var i = 0; i < n; i++) dot(query, corpus[i])];
    final selected = <int>[];
    final candidates = List<int>.generate(n, (i) => i);

    while (selected.length < k && candidates.isNotEmpty) {
      var bestIdx = -1;
      var bestScore = -double.infinity;
      for (final c in candidates) {
        var maxSimToSelected = 0.0;
        for (final s in selected) {
          final sim = dot(corpus[c], corpus[s]);
          if (sim > maxSimToSelected) maxSimToSelected = sim;
        }
        final mmrScore =
            lambda * relevance[c] - (1 - lambda) * maxSimToSelected;
        if (mmrScore > bestScore) {
          bestScore = mmrScore;
          bestIdx = c;
        }
      }
      selected.add(bestIdx);
      candidates.remove(bestIdx);
    }
    return [for (final i in selected) ScoredIndex(i, relevance[i])];
  }
}
