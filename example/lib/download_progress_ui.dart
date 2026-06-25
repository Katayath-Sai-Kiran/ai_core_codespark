// Scenario: a realistic first-run UI that shows model-download progress, then
// reveals the app. The ~23 MB model downloads once and is cached; later launches
// skip straight past this screen.
//
// It also handles the two first-run failure modes with a retry button:
//   • offline   -> ModelDownloadOfflineException
//   • no space  -> InsufficientStorageException
import 'package:ai_core_codespark/ai_core_codespark.dart';
import 'package:flutter/material.dart';

void main() => runApp(const MaterialApp(home: ModelLoaderScreen()));

class ModelLoaderScreen extends StatefulWidget {
  const ModelLoaderScreen({super.key});

  @override
  State<ModelLoaderScreen> createState() => _ModelLoaderScreenState();
}

class _ModelLoaderScreenState extends State<ModelLoaderScreen> {
  final _engine = CodesparkEngine(model: ModelCatalog.miniLmL6V2);

  double? _progress; // null = indeterminate
  bool _ready = false;
  String? _error;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    setState(() => _error = null);
    try {
      await _engine.initialize(onProgress: (received, total) {
        if (total > 0 && mounted) {
          setState(() => _progress = received / total);
        }
      });
      if (mounted) setState(() => _ready = true);
    } on ModelDownloadOfflineException {
      if (mounted) {
        setState(() => _error = 'You appear to be offline. Connect and retry.');
      }
    } on InsufficientStorageException {
      if (mounted) {
        setState(() => _error = 'Not enough storage for the model (~23 MB).');
      }
    } catch (e) {
      if (mounted) setState(() => _error = 'Failed to load model: $e');
    }
  }

  @override
  void dispose() {
    _engine.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (_ready) {
      return const Scaffold(
        body: Center(child: Text('Model ready — search away!')),
      );
    }

    return Scaffold(
      body: Center(
        child: _error != null
            ? Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  const Icon(Icons.cloud_off, size: 40),
                  const SizedBox(height: 12),
                  Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 32),
                    child: Text(_error!, textAlign: TextAlign.center),
                  ),
                  const SizedBox(height: 16),
                  FilledButton(onPressed: _load, child: const Text('Retry')),
                ],
              )
            : Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  CircularProgressIndicator(value: _progress),
                  const SizedBox(height: 16),
                  Text(_progress == null
                      ? 'Preparing…'
                      : 'Downloading model… ${(_progress! * 100).round()}%'),
                ],
              ),
      ),
    );
  }
}
