import 'dart:math' as math;
import 'dart:typed_data';

import 'errors.dart';

/// Applies an `apply_activation` function element-wise (softmax over all values).
Float32List applyActivation(String function, Float32List values) =>
    switch (function) {
      'softmax' => softmax(values),
      'sigmoid' => sigmoid(values),
      'relu' => Float32List.fromList([for (final v in values) v < 0 ? 0.0 : v]),
      'none' || 'identity' => values,
      _ => throw PipelineException(
        'apply_activation',
        'Unsupported activation: $function',
      ),
    };

Float32List softmax(Float32List values) {
  if (values.isEmpty) return values;
  var maxV = values[0];
  for (final v in values) {
    if (v > maxV) maxV = v;
  }
  final out = Float32List(values.length);
  var sum = 0.0;
  for (var i = 0; i < values.length; i++) {
    final e = math.exp(values[i] - maxV);
    out[i] = e;
    sum += e;
  }
  for (var i = 0; i < out.length; i++) {
    out[i] = out[i] / sum;
  }
  return out;
}

Float32List sigmoid(Float32List values) => Float32List.fromList([
  for (final v in values) 1.0 / (1.0 + math.exp(-v)),
]);

/// True if the values already look like a probability distribution, so a
/// softmax would distort them (e.g. a model with a built-in softmax layer).
bool looksLikeProbabilities(Float32List values, {double tolerance = 1e-3}) {
  var sum = 0.0;
  for (final v in values) {
    if (v < -tolerance || v > 1 + tolerance) return false;
    sum += v;
  }
  return (sum - 1.0).abs() < 0.01;
}
