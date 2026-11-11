import 'dart:math' as math;
import 'dart:typed_data';

/// What the engine needs from a tokenizer. Implemented by the app's
/// TokenizerService and by the package's own tokenizers.
abstract class TextTokenizer {
  /// Token IDs for [text]. With [padding], the result is exactly [maxLength]
  /// long (right-padded with [padId]).
  List<int> encode(
    String text, {
    int maxLength = 512,
    bool padding = true,
    bool truncation = true,
    bool addSpecialTokens = true,
  });

  String decode(List<int> tokenIds, {bool skipSpecialTokens = true});

  int get padId;

  /// End-of-sequence token, when the tokenizer defines one.
  int? get eosId;
}

/// Sampling settings of a `generate` step.
class GenerationOptions {
  final int maxNewTokens;
  final double temperature;
  final bool doSample;
  final int? eosTokenId;
  final double repetitionPenalty;

  const GenerationOptions({
    this.maxNewTokens = 128,
    this.temperature = 1.0,
    this.doSample = false,
    this.eosTokenId,
    this.repetitionPenalty = 1.3,
  });
}

/// Picks the next token from one position's [logits].
///
/// Applies the repetition penalty (HuggingFace convention: divide positive
/// logits, multiply negative ones) to every token in [history], then takes the
/// argmax, or samples from the temperature-scaled distribution.
int pickNextToken(
  Float32List logits,
  Iterable<int> history,
  GenerationOptions options,
  math.Random random,
) {
  final scores = Float64List.fromList(logits);
  if (options.repetitionPenalty != 1.0) {
    for (final id in history.toSet()) {
      if (id >= 0 && id < scores.length) {
        scores[id] = scores[id] > 0
            ? scores[id] / options.repetitionPenalty
            : scores[id] * options.repetitionPenalty;
      }
    }
  }

  var best = 0;
  for (var i = 1; i < scores.length; i++) {
    if (scores[i] > scores[best]) best = i;
  }
  if (!options.doSample || options.temperature <= 0) return best;

  // Softmax relative to the max, so exp() cannot overflow.
  final maxScore = scores[best];
  var sum = 0.0;
  for (var i = 0; i < scores.length; i++) {
    scores[i] = math.exp((scores[i] - maxScore) / options.temperature);
    sum += scores[i];
  }
  var r = random.nextDouble() * sum;
  for (var i = 0; i < scores.length; i++) {
    r -= scores[i];
    if (r <= 0) return i;
  }
  return best;
}
