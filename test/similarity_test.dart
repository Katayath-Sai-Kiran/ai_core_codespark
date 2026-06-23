import 'dart:typed_data';

import 'package:ai_core_codespark/ai_core_codespark.dart';
import 'package:flutter_test/flutter_test.dart';

Float32List v(List<double> x) => Float32List.fromList(x);

void main() {
  group('Similarity', () {
    test('cosine of identical vectors is 1', () {
      expect(Similarity.cosine(v([1, 2, 3]), v([1, 2, 3])), closeTo(1.0, 1e-6));
    });

    test('cosine of orthogonal vectors is 0', () {
      expect(Similarity.cosine(v([1, 0]), v([0, 1])), closeTo(0.0, 1e-6));
    });

    test('topK ranks by similarity and respects threshold', () {
      final q = v([1, 0]);
      final corpus = [
        v([1, 0]),
        v([0, 1]),
        v([0.9, 0.1])
      ];
      final hits = Similarity.topK(q, corpus, k: 2, threshold: 0.5);
      expect(hits.first.index, 0);
      expect(hits.length, 2);
      expect(hits.every((h) => h.score >= 0.5), isTrue);
    });

    test('Pooling.l2Normalize produces unit vectors', () {
      final n = Pooling.l2Normalize(v([3, 4]));
      expect(Similarity.dot(n, n), closeTo(1.0, 1e-6));
    });
  });

  group('VectorStore', () {
    test('search returns nearest record', () {
      final store = VectorStore()
        ..add(VectorRecord(id: 'a', vector: Pooling.l2Normalize(v([1, 0]))))
        ..add(VectorRecord(id: 'b', vector: Pooling.l2Normalize(v([0, 1]))));
      final hits = store.search(Pooling.l2Normalize(v([0.9, 0.1])), k: 1);
      expect(hits.first.record.id, 'a');
    });

    test('json round-trips', () {
      final store = VectorStore()
        ..add(VectorRecord(
            id: 'a', vector: v([0.1, 0.2]), metadata: {'k': 'val'}));
      final copy = VectorStore()..loadJson(store.toJson());
      expect(copy.records.single.id, 'a');
      expect(copy.records.single.metadata['k'], 'val');
    });
  });
}
