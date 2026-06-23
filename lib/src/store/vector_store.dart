import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import '../similarity/similarity.dart';

/// One stored item: an id, its vector, and arbitrary metadata to return on hit.
class VectorRecord {
  final String id;
  final Float32List vector;
  final Map<String, dynamic> metadata;

  const VectorRecord({
    required this.id,
    required this.vector,
    this.metadata = const {},
  });
}

/// A search hit from a [VectorStore] query.
class SearchHit {
  final VectorRecord record;
  final double score;
  const SearchHit(this.record, this.score);
}

/// In-memory vector store with brute-force search and JSON persistence.
///
/// Brute force is O(n·d) per query — perfectly fine up to tens of thousands of
/// items on-device. Beyond that, swap in an ANN index (HNSW); the public API
/// here is designed to stay stable when that happens.
class VectorStore {
  final List<VectorRecord> _records = [];

  int get length => _records.length;
  List<VectorRecord> get records => List.unmodifiable(_records);

  void add(VectorRecord record) => _records.add(record);
  void addAll(Iterable<VectorRecord> records) => _records.addAll(records);
  void clear() => _records.clear();

  bool remove(String id) {
    final before = _records.length;
    _records.removeWhere((r) => r.id == id);
    return _records.length != before;
  }

  /// Returns the top-[k] hits for [query], optionally above [threshold].
  /// Assumes vectors are L2-normalized (uses dot product internally).
  List<SearchHit> search(Float32List query, {int k = 10, double? threshold}) {
    final corpus = _records.map((r) => r.vector).toList();
    final scored = Similarity.topK(query, corpus, k: k, threshold: threshold);
    return [for (final s in scored) SearchHit(_records[s.index], s.score)];
  }

  /// Diversity-aware search (see [Similarity.mmr]).
  List<SearchHit> searchDiverse(Float32List query,
      {int k = 10, double lambda = 0.5}) {
    final corpus = _records.map((r) => r.vector).toList();
    final scored = Similarity.mmr(query, corpus, k: k, lambda: lambda);
    return [for (final s in scored) SearchHit(_records[s.index], s.score)];
  }

  // --- Persistence -------------------------------------------------------

  /// Serializes to a compact JSON map. Vectors are stored as plain number
  /// lists; for large corpora prefer [saveToFile] which can be swapped for a
  /// binary format without touching callers.
  Map<String, dynamic> toJson() => {
        'version': 1,
        'records': [
          for (final r in _records)
            {
              'id': r.id,
              'vector': r.vector.toList(),
              'metadata': r.metadata,
            }
        ],
      };

  void loadJson(Map<String, dynamic> json) {
    clear();
    for (final raw in (json['records'] as List)) {
      final m = raw as Map<String, dynamic>;
      _records.add(VectorRecord(
        id: m['id'] as String,
        vector: Float32List.fromList(
            (m['vector'] as List).map((v) => (v as num).toDouble()).toList()),
        metadata: (m['metadata'] as Map?)?.cast<String, dynamic>() ?? const {},
      ));
    }
  }

  Future<void> saveToFile(String path) async {
    await File(path).writeAsString(jsonEncode(toJson()));
  }

  Future<void> loadFromFile(String path) async {
    final content = await File(path).readAsString();
    loadJson(jsonDecode(content) as Map<String, dynamic>);
  }
}
