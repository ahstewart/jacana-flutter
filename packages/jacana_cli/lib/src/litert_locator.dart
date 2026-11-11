import 'dart:ffi';
import 'dart:io';

import 'package:path/path.dart' as p;

import 'litert_bindings.dart';

/// Finds a LiteRT shared library that exports the TFLite C API.
///
/// Search order:
///   1. [explicit] (the --litert-lib flag)
///   2. the JACANA_LITERT_LIB environment variable
///   3. a `native/` folder next to the CLI package
///   4. the `ai-edge-litert` Python package — the same build the backend
///      validator uses, so both verify against one runtime
///      (`pip install ai-edge-litert`)
class LiteRtLocator {
  /// Every location that was tried, for the error message.
  final List<String> tried = [];

  String? locate({String? explicit}) {
    final env = Platform.environment['JACANA_LITERT_LIB'];
    for (final candidate in [explicit, env]) {
      if (candidate == null || candidate.isEmpty) continue;
      return _usable(candidate) ? candidate : null;
    }
    for (final dir in [_packageNativeDir(), ..._pythonPackageDirs()]) {
      final found = _searchDir(dir);
      if (found != null) return found;
    }
    return null;
  }

  String describeFailure() =>
      'No LiteRT library found. Install it with `pip install ai-edge-litert`, or pass '
      '--litert-lib / set JACANA_LITERT_LIB to a library that exports the TFLite C API.\n'
      'Tried:\n${tried.map((t) => '  $t').join('\n')}';

  static String get _extension =>
      Platform.isWindows ? '.dll' : (Platform.isMacOS ? '.dylib' : '.so');

  bool _usable(String path) {
    if (!File(path).existsSync()) {
      tried.add('$path (not found)');
      return false;
    }
    try {
      if (LiteRtBindings.isUsable(DynamicLibrary.open(path))) return true;
      tried.add('$path (no TFLite C API)');
    } catch (e) {
      tried.add('$path (failed to load: $e)');
    }
    return false;
  }

  String? _searchDir(String? dir) {
    if (dir == null) return null;
    final directory = Directory(dir);
    if (!directory.existsSync()) {
      tried.add('$dir (not found)');
      return null;
    }
    bool isRuntimeLibrary(String name) {
      final lower = name.toLowerCase();
      // macOS wheels may ship the library as .so; never try Python extension modules.
      return (lower.endsWith(_extension) || lower.endsWith('.so')) &&
          (lower.contains('litert') || lower.contains('tensorflowlite')) &&
          !lower.contains('pywrap') &&
          !lower.contains('accelerator');
    }

    final candidates = [
      for (final entry in directory.listSync())
        if (entry is File && isRuntimeLibrary(p.basename(entry.path))) entry.path,
    ]..sort();
    if (candidates.isEmpty) tried.add('$dir (no LiteRT library inside)');
    for (final candidate in candidates) {
      if (_usable(candidate)) return candidate;
    }
    return null;
  }

  /// `native/` at the package root, whether running from source or a snapshot.
  static String? _packageNativeDir() {
    final script = Platform.script;
    if (script.scheme != 'file') return null;
    var dir = p.dirname(script.toFilePath());
    for (var i = 0; i < 4; i++) {
      if (File(p.join(dir, 'pubspec.yaml')).existsSync()) return p.join(dir, 'native');
      dir = p.dirname(dir);
    }
    return null;
  }

  List<String> _pythonPackageDirs() {
    const script = 'import ai_edge_litert, os; print(os.path.dirname(ai_edge_litert.__file__))';
    final dirs = <String>[];
    for (final python in ['python3', 'python']) {
      try {
        final result = Process.runSync(python, ['-c', script]);
        final dir = (result.stdout as String).trim();
        if (result.exitCode == 0 && dir.isNotEmpty) {
          if (!dirs.contains(dir)) dirs.add(dir);
        } else {
          tried.add('$python: ai-edge-litert is not installed');
        }
      } on ProcessException {
        tried.add('$python: not on PATH');
      }
    }
    return dirs;
  }
}
