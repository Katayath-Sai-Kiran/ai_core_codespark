import 'dart:convert';
import 'dart:typed_data';

import 'basic_tokenizer.dart';
import 'encoding.dart';
import 'wordpiece_tokenizer.dart';

/// End-to-end BERT/WordPiece tokenizer: text → [Encoding] ready for ONNX.
///
/// Construct it from a `vocab.txt` (one token per line, id == line number) via
/// [BertTokenizer.fromVocabString], which is what ships beside every BERT-style
/// model. SentencePiece models (E5/T5) need a different tokenizer — see the
/// roadmap note in README.
class BertTokenizer {
  final Map<String, int> vocab;
  final BasicTokenizer _basic;
  final WordpieceTokenizer _wordpiece;

  final String clsToken;
  final String sepToken;
  final String padToken;
  final String unkToken;

  /// Maximum sequence length including `[CLS]`/`[SEP]`. Sentences longer than
  /// this are truncated.
  final int maxLength;

  BertTokenizer({
    required this.vocab,
    bool doLowerCase = true,
    this.clsToken = '[CLS]',
    this.sepToken = '[SEP]',
    this.padToken = '[PAD]',
    this.unkToken = '[UNK]',
    this.maxLength = 256,
  })  : _basic = BasicTokenizer(doLowerCase: doLowerCase),
        _wordpiece = WordpieceTokenizer(vocab: vocab, unkToken: unkToken) {
    for (final t in [clsToken, sepToken, padToken, unkToken]) {
      if (!vocab.containsKey(t)) {
        throw ArgumentError('Vocab is missing required special token "$t".');
      }
    }
  }

  /// Parses a standard `vocab.txt` (one token per line).
  factory BertTokenizer.fromVocabString(
    String vocabTxt, {
    bool doLowerCase = true,
    int maxLength = 256,
  }) {
    final vocab = <String, int>{};
    final lines = const LineSplitter().convert(vocabTxt);
    for (var i = 0; i < lines.length; i++) {
      // Tokens are stored verbatim; do NOT trim, a trailing space can be a token.
      final tok = lines[i].replaceAll('\r', '');
      vocab[tok] = i;
    }
    return BertTokenizer(
      vocab: vocab,
      doLowerCase: doLowerCase,
      maxLength: maxLength,
    );
  }

  int get _padId => vocab[padToken]!;

  /// Tokenizes [text] into subwords (without special tokens). Mostly for tests.
  List<String> tokenizeToStrings(String text) {
    final out = <String>[];
    for (final tok in _basic.tokenize(text)) {
      out.addAll(_wordpiece.tokenize(tok));
    }
    return out;
  }

  /// Full encode for a single sentence, with `[CLS]`/`[SEP]`, truncation and
  /// optional padding to a fixed [padTo] length (defaults to the true length).
  Encoding encode(String text, {int? padTo}) {
    var pieces = tokenizeToStrings(text);

    // Truncate to leave room for [CLS] and [SEP].
    final maxBody = maxLength - 2;
    if (pieces.length > maxBody) pieces = pieces.sublist(0, maxBody);

    final tokens = <String>[clsToken, ...pieces, sepToken];
    final ids = tokens.map((t) => vocab[t] ?? vocab[unkToken]!).toList();

    final targetLen =
        padTo == null ? ids.length : (padTo < ids.length ? ids.length : padTo);

    final inputIds = Int64List(targetLen);
    final attention = Int64List(targetLen);
    final typeIds = Int64List(targetLen); // all zeros for single sentence
    final outTokens = <String>[];

    for (var i = 0; i < targetLen; i++) {
      if (i < ids.length) {
        inputIds[i] = ids[i];
        attention[i] = 1;
        outTokens.add(tokens[i]);
      } else {
        inputIds[i] = _padId;
        attention[i] = 0;
        outTokens.add(padToken);
      }
    }

    return Encoding(
      inputIds: inputIds,
      attentionMask: attention,
      tokenTypeIds: typeIds,
      tokens: outTokens,
    );
  }

  /// Encodes a batch, padding every row to the longest sequence in the batch
  /// (dynamic padding — cheaper than always padding to [maxLength]).
  List<Encoding> encodeBatch(List<String> texts) {
    final raw = texts.map((t) => encode(t)).toList();
    final longest = raw.fold<int>(0, (m, e) => e.length > m ? e.length : m);
    return texts.map((t) => encode(t, padTo: longest)).toList();
  }
}
