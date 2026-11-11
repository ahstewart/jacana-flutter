/// Thrown when a pipeline step cannot run with the config and data it was given.
///
/// Steps fail fast with this instead of passing data through unchanged, so a bad
/// config surfaces at the step that is wrong rather than as a shape error later.
class PipelineException implements Exception {
  final String step;
  final String message;

  PipelineException(this.step, this.message);

  @override
  String toString() => 'PipelineException[$step]: $message';
}
