/// Greedy longest-match-first WordPiece tokenization — the second half of BERT
/// tokenization, applied to each whitespace token produced by [BasicTokenizer].
///
/// Port of HuggingFace `WordpieceTokenizer.tokenize`.
class WordpieceTokenizer {
  final Map<String, int> vocab;
  final String unkToken;
  final int maxInputCharsPerWord;

  const WordpieceTokenizer({
    required this.vocab,
    this.unkToken = '[UNK]',
    this.maxInputCharsPerWord = 100,
  });

  /// Splits a single pre-token into subwords. Continuation subwords carry the
  /// `##` prefix. A word longer than [maxInputCharsPerWord], or one with any
  /// unmatchable span, collapses to a single [unkToken].
  List<String> tokenize(String token) {
    final chars = token.runes.toList();
    if (chars.length > maxInputCharsPerWord) return [unkToken];

    final subTokens = <String>[];
    var start = 0;
    while (start < chars.length) {
      var end = chars.length;
      String? curSubstr;
      while (start < end) {
        var substr = String.fromCharCodes(chars.sublist(start, end));
        if (start > 0) substr = '##$substr';
        if (vocab.containsKey(substr)) {
          curSubstr = substr;
          break;
        }
        end--;
      }
      if (curSubstr == null) {
        // Any unmatchable span makes the whole word [UNK].
        return [unkToken];
      }
      subTokens.add(curSubstr);
      start = end;
    }
    return subTokens;
  }
}
