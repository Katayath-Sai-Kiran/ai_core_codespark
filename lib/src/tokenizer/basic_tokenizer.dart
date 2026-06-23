import 'package:unorm_dart/unorm_dart.dart' as unorm;

/// Performs the pre-tokenization steps BERT runs *before* WordPiece:
/// whitespace/control cleaning, optional Chinese-char spacing, optional
/// lower-casing + accent stripping, and punctuation splitting.
///
/// This must match HuggingFace's `BasicTokenizer` exactly — any divergence
/// shifts the subwords WordPiece sees and silently corrupts every embedding.
///
/// VERIFY: run the parity test in test/tokenizer_parity_test.dart against
/// `transformers.BertTokenizer` output before trusting this in production.
class BasicTokenizer {
  final bool doLowerCase;

  const BasicTokenizer({this.doLowerCase = true});

  /// Splits [text] into whitespace/punctuation-delimited tokens.
  List<String> tokenize(String text) {
    final cleaned = _cleanText(text);
    final spaced = _tokenizeChineseChars(cleaned);

    final origTokens = _whitespaceSplit(spaced);
    final out = <String>[];
    for (var token in origTokens) {
      if (doLowerCase) {
        token = token.toLowerCase();
        token = _stripAccents(token);
      }
      out.addAll(_splitOnPunctuation(token));
    }
    // Re-join then re-split to normalize any whitespace introduced above.
    return _whitespaceSplit(out.join(' '));
  }

  /// Removes invalid/control characters and normalizes all whitespace to a
  /// single space — mirrors `_clean_text`.
  String _cleanText(String text) {
    final sb = StringBuffer();
    for (final cp in text.runes) {
      if (cp == 0 || cp == 0xFFFD || _isControl(cp)) continue;
      sb.write(_isWhitespace(cp) ? ' ' : String.fromCharCode(cp));
    }
    return sb.toString();
  }

  /// NFD-normalize then drop combining marks (Unicode category Mn).
  /// Without `unorm` this step is impossible to do correctly in Dart, which is
  /// exactly why it is a dependency.
  String _stripAccents(String text) {
    final nfd = unorm.nfd(text);
    final sb = StringBuffer();
    for (final cp in nfd.runes) {
      if (_isCombiningMark(cp)) continue;
      sb.write(String.fromCharCode(cp));
    }
    return sb.toString();
  }

  /// Adds spaces around CJK ideographs so each becomes its own token, matching
  /// `_tokenize_chinese_chars`.
  String _tokenizeChineseChars(String text) {
    final sb = StringBuffer();
    for (final cp in text.runes) {
      if (_isChineseChar(cp)) {
        sb.write(' ');
        sb.write(String.fromCharCode(cp));
        sb.write(' ');
      } else {
        sb.write(String.fromCharCode(cp));
      }
    }
    return sb.toString();
  }

  /// Splits a token so every punctuation char becomes its own token, matching
  /// `_run_split_on_punc`.
  List<String> _splitOnPunctuation(String token) {
    final out = <String>[];
    final chars = token.runes.toList();
    var startNewWord = true;
    final current = StringBuffer();
    for (final cp in chars) {
      if (_isPunctuation(cp)) {
        if (current.isNotEmpty) {
          out.add(current.toString());
          current.clear();
        }
        out.add(String.fromCharCode(cp));
        startNewWord = true;
      } else {
        if (startNewWord) startNewWord = false;
        current.write(String.fromCharCode(cp));
      }
    }
    if (current.isNotEmpty) out.add(current.toString());
    return out;
  }

  List<String> _whitespaceSplit(String text) =>
      text.split(RegExp(r'\s+')).where((t) => t.isNotEmpty).toList();

  // --- Unicode classification helpers (port of BERT's _is_* functions) ---

  bool _isWhitespace(int cp) {
    if (cp == 0x20 || cp == 0x09 || cp == 0x0A || cp == 0x0D) return true;
    // Zs category (space separators).
    return cp == 0xA0 ||
        cp == 0x1680 ||
        (cp >= 0x2000 && cp <= 0x200A) ||
        cp == 0x202F ||
        cp == 0x205F ||
        cp == 0x3000;
  }

  bool _isControl(int cp) {
    if (cp == 0x09 || cp == 0x0A || cp == 0x0D) return false; // treated as ws
    // C0/C1 control + Cc/Cf ranges (approximation of category C* sans format).
    return (cp >= 0x00 && cp <= 0x1F) ||
        (cp >= 0x7F && cp <= 0x9F) ||
        cp == 0xAD; // soft hyphen (Cf)
  }

  /// Combining Diacritical Marks blocks (category Mn coverage used by BERT).
  bool _isCombiningMark(int cp) {
    return (cp >= 0x0300 && cp <= 0x036F) ||
        (cp >= 0x1AB0 && cp <= 0x1AFF) ||
        (cp >= 0x1DC0 && cp <= 0x1DFF) ||
        (cp >= 0x20D0 && cp <= 0x20FF) ||
        (cp >= 0xFE20 && cp <= 0xFE2F);
  }

  bool _isChineseChar(int cp) {
    return (cp >= 0x4E00 && cp <= 0x9FFF) ||
        (cp >= 0x3400 && cp <= 0x4DBF) ||
        (cp >= 0x20000 && cp <= 0x2A6DF) ||
        (cp >= 0x2A700 && cp <= 0x2B73F) ||
        (cp >= 0x2B740 && cp <= 0x2B81F) ||
        (cp >= 0x2B820 && cp <= 0x2CEAF) ||
        (cp >= 0xF900 && cp <= 0xFAFF) ||
        (cp >= 0x2F800 && cp <= 0x2FA1F);
  }

  /// BERT treats all ASCII non-alphanumeric chars as punctuation, plus the
  /// Unicode P* categories. We cover ASCII exactly and approximate P* by range.
  bool _isPunctuation(int cp) {
    if ((cp >= 33 && cp <= 47) ||
        (cp >= 58 && cp <= 64) ||
        (cp >= 91 && cp <= 96) ||
        (cp >= 123 && cp <= 126)) {
      return true;
    }
    // Common Unicode punctuation blocks.
    return (cp >= 0x2000 && cp <= 0x206F) ||
        (cp >= 0x3000 && cp <= 0x303F) ||
        (cp >= 0xFF00 && cp <= 0xFFEF);
  }
}
