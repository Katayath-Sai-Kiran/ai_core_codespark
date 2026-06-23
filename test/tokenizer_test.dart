import 'package:ai_core_codespark/ai_core_codespark.dart';
import 'package:flutter_test/flutter_test.dart';

/// A tiny uncased vocab covering the test cases. In production the vocab comes
/// from the model's real `vocab.txt` (~30k tokens).
const _vocabLines = [
  '[PAD]', // 0
  '[UNK]', // 1
  '[CLS]', // 2
  '[SEP]', // 3
  'hello', // 4
  'world', // 5
  'un', // 6
  '##aff', // 7
  '##able', // 8
  'play', // 9
  '##ing', // 10
  ',', // 11
  '.', // 12
  'cafe', // 13
];

BertTokenizer _tok() =>
    BertTokenizer.fromVocabString(_vocabLines.join('\n'), doLowerCase: true);

void main() {
  group('BasicTokenizer behavior via BertTokenizer', () {
    test('lowercases and splits on whitespace', () {
      expect(_tok().tokenizeToStrings('Hello World'), ['hello', 'world']);
    });

    test('splits punctuation into its own tokens', () {
      expect(_tok().tokenizeToStrings('hello, world.'),
          ['hello', ',', 'world', '.']);
    });

    test('strips accents (café -> cafe)', () {
      // VERIFY: this is the unorm_dart NFD path. If it fails, accent stripping
      // is the first thing to debug against HuggingFace output.
      expect(_tok().tokenizeToStrings('Café'), ['cafe']);
    });
  });

  group('WordPiece', () {
    test('greedy longest-match subwords', () {
      expect(_tok().tokenizeToStrings('unaffable'), ['un', '##aff', '##able']);
    });

    test('playing -> play ##ing', () {
      expect(_tok().tokenizeToStrings('playing'), ['play', '##ing']);
    });

    test('unknown word collapses to [UNK]', () {
      expect(_tok().tokenizeToStrings('zzzz'), ['[UNK]']);
    });
  });

  group('encode()', () {
    test('wraps with [CLS]/[SEP] and builds mask', () {
      final e = _tok().encode('hello world');
      expect(e.tokens, ['[CLS]', 'hello', 'world', '[SEP]']);
      expect(e.inputIds.toList(), [2, 4, 5, 3]);
      expect(e.attentionMask.toList(), [1, 1, 1, 1]);
      expect(e.tokenTypeIds.toList(), [0, 0, 0, 0]);
    });

    test('batch pads to longest and zeroes mask on padding', () {
      final b = _tok().encodeBatch(['hello', 'hello world']);
      expect(b[0].length, b[1].length, reason: 'rows padded to equal length');
      expect(b[0].attentionMask.last, 0, reason: 'short row ends in padding');
    });
  });
}
