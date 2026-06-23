import 'dart:typed_data';

/// The result of tokenizing one piece of text, in the exact shape an
/// ONNX BERT-family model expects.
///
/// All three lists have the same length ([length]) and are already padded /
/// truncated to the sequence the model will run on.
class Encoding {
  /// Vocabulary ids, including the special `[CLS]` … `[SEP]` tokens.
  final Int64List inputIds;

  /// 1 for real tokens, 0 for padding. Used by mean pooling so padding does
  /// not contribute to the sentence vector.
  final Int64List attentionMask;

  /// Segment ids. Always 0 for single-sentence embedding models, but BERT
  /// graphs still require the input.
  final Int64List tokenTypeIds;

  /// The human-readable subword tokens, kept for debugging / verification.
  final List<String> tokens;

  const Encoding({
    required this.inputIds,
    required this.attentionMask,
    required this.tokenTypeIds,
    required this.tokens,
  });

  int get length => inputIds.length;

  @override
  String toString() => 'Encoding(${tokens.join(' ')})';
}
