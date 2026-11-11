import 'tensor.dart';

/// A record of what happened at each stage of a pipeline run.
///
/// jacana-cli prints it, and verification feeds it back to the config
/// generator: "input was float32 [1,3,224,224] in [-2.1, 2.6]" says far more
/// about a wrong config than "invoke failed".
class PipelineTrace {
  final List<Map<String, dynamic>> events = [];

  void note(String stage, String message, [Map<String, dynamic> extra = const {}]) {
    events.add({'stage': stage, 'message': message, ...extra});
  }

  void tensor(String stage, String name, Tensor tensor, [String? message]) {
    final stats = tensor.stats();
    events.add({
      'stage': stage,
      'tensor': name,
      'shape': tensor.shape,
      'dtype': tensor.dtype.name,
      'min': _round(stats.min),
      'max': _round(stats.max),
      'mean': _round(stats.mean),
      if (message != null) 'message': message,
    });
  }

  // NaN / infinity are exactly what a trace needs to show, and JSON has no
  // number for them.
  static Object _round(double v) =>
      v.isFinite ? double.parse(v.toStringAsPrecision(6)) : '$v';
}
