import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_edge_ai/flutter_edge_ai.dart';
import 'package:flutter_edge_ai_litertlm/flutter_edge_ai_litertlm.dart';
import 'package:image_picker/image_picker.dart';

// نموذج Gemma 4 E2B: بيفهم نص وصور (حوالي 2.6 جيجا، بيتنزل مرة واحدة بس)
const modelUrl =
    'https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it.litertlm';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await FlutterEdgeAi.initialize(inferenceEngines: const [LiteRtLmEngine()]);
  runApp(const App());
}

class App extends StatelessWidget {
  const App({super.key});

  @override
  Widget build(BuildContext context) => MaterialApp(
        title: 'اسألني',
        debugShowCheckedModeBanner: false,
        theme: ThemeData(colorSchemeSeed: Colors.indigo),
        // الواجهة من اليمين للشمال
        builder: (context, child) =>
            Directionality(textDirection: TextDirection.rtl, child: child!),
        home: const ChatScreen(),
      );
}

class Msg {
  Msg(this.text, {required this.fromUser, this.image});
  String text;
  final bool fromUser;
  final Uint8List? image;
}

class ChatScreen extends StatefulWidget {
  const ChatScreen({super.key});

  @override
  State<ChatScreen> createState() => _ChatScreenState();
}

class _ChatScreenState extends State<ChatScreen> {
  final _input = TextEditingController();
  final _scroll = ScrollController();
  final _picker = ImagePicker();
  final _messages = <Msg>[];

  InferenceModel? _model;
  dynamic _chat;
  Uint8List? _image;
  bool _busy = false;
  int _progress = 0;
  String? _error;

  @override
  void initState() {
    super.initState();
    _setup();
  }

  Future<void> _setup() async {
    setState(() => _error = null);
    try {
      // لو النموذج متنزل قبل كده مش هينزله تاني
      await FlutterEdgeAi.installModel(
        modelType: ModelType.gemma4,
        fileType: ModelFileType.litertlm,
      )
          .fromNetwork(modelUrl, foreground: true)
          .withProgress((p) {
            if (mounted) setState(() => _progress = p);
          })
          .install();

      try {
        _model = await _load(PreferredBackend.gpu); // أسرع
      } catch (_) {
        _model = await _load(PreferredBackend.cpu); // لو الـ GPU مش مدعوم
      }
      _chat = await _model!.openChat(supportImage: true);
      if (mounted) setState(() {});
    } catch (e) {
      if (mounted) setState(() => _error = '$e');
    }
  }

  Future<InferenceModel> _load(PreferredBackend backend) =>
      FlutterEdgeAi.getActiveModel(
        maxTokens: 4096,
        preferredBackend: backend,
        supportImage: true,
        maxNumImages: 1,
      );

  Future<void> _pick(ImageSource source) async {
    final file = await _picker.pickImage(
      source: source,
      maxWidth: 1024,
      maxHeight: 1024,
    );
    if (file == null) return;
    final bytes = await file.readAsBytes();
    if (mounted) setState(() => _image = bytes);
  }

  Future<void> _newChat() async {
    await _chat?.close();
    _chat = await _model!.openChat(supportImage: true);
    if (mounted) {
      setState(() {
        _messages.clear();
        _image = null;
      });
    }
  }

  Future<void> _send() async {
    final typed = _input.text.trim();
    final image = _image;
    if (_busy || _chat == null || (typed.isEmpty && image == null)) return;

    final prompt = typed.isNotEmpty
        ? typed
        : 'اقرأ السؤال اللي في الصورة وحله خطوة خطوة، وجاوب بالعربي.';
    final answer = Msg('', fromUser: false);

    setState(() {
      _messages.add(Msg(typed, fromUser: true, image: image));
      _messages.add(answer);
      _input.clear();
      _image = null;
      _busy = true;
    });
    _scrollDown();

    try {
      // كل صورة بتبدأ محادثة جديدة علشان الذاكرة متتمليش
      if (image != null) {
        await _chat.close();
        _chat = await _model!.openChat(supportImage: true);
      }

      await _chat.addQueryChunk(
        image == null
            ? Message.text(text: prompt, isUser: true)
            : Message.withImages(
                text: prompt, imageBytes: [image], isUser: true),
      );

      // الرد بيظهر كلمة كلمة
      await for (final response in _chat.generateChatResponseAsync()) {
        if (response is TextResponse && mounted) {
          setState(() => answer.text += response.token);
          _scrollDown();
        }
      }
    } catch (e) {
      if (mounted) {
        setState(() => answer.text = 'حصل خطأ: $e\nجرب تبدأ محادثة جديدة.');
      }
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  void _scrollDown() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scroll.hasClients) {
        _scroll.jumpTo(_scroll.position.maxScrollExtent);
      }
    });
  }

  @override
  void dispose() {
    _input.dispose();
    _scroll.dispose();
    _chat?.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('اسألني'),
        actions: [
          IconButton(
            tooltip: 'محادثة جديدة',
            icon: const Icon(Icons.add_comment),
            onPressed: _chat == null || _busy ? null : _newChat,
          ),
        ],
      ),
      body: SafeArea(child: _chat == null ? _loading() : _chatView()),
    );
  }

  Widget _loading() => Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: _error != null
              ? Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Text('حصل خطأ: $_error', textAlign: TextAlign.center),
                    const SizedBox(height: 16),
                    FilledButton(
                        onPressed: _setup, child: const Text('حاول تاني')),
                  ],
                )
              : Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    const CircularProgressIndicator(),
                    const SizedBox(height: 16),
                    Text(
                      _progress < 100
                          ? 'جاري تنزيل النموذج: $_progress%\nأول مرة بس، خليك على واي فاي'
                          : 'جاري تشغيل النموذج...',
                      textAlign: TextAlign.center,
                    ),
                  ],
                ),
        ),
      );

  Widget _chatView() => Column(
        children: [
          Expanded(
            child: ListView.builder(
              controller: _scroll,
              padding: const EdgeInsets.all(12),
              itemCount: _messages.length,
              itemBuilder: (context, i) => _bubble(_messages[i]),
            ),
          ),
          if (_busy) const LinearProgressIndicator(),
          if (_image != null)
            Stack(
              children: [
                Padding(
                  padding: const EdgeInsets.all(8),
                  child: Image.memory(_image!, height: 120),
                ),
                IconButton.filled(
                  icon: const Icon(Icons.close, size: 16),
                  onPressed: () => setState(() => _image = null),
                ),
              ],
            ),
          Padding(
            padding: const EdgeInsets.all(8),
            child: Row(
              children: [
                IconButton(
                  icon: const Icon(Icons.camera_alt),
                  onPressed: _busy ? null : () => _pick(ImageSource.camera),
                ),
                IconButton(
                  icon: const Icon(Icons.photo),
                  onPressed: _busy ? null : () => _pick(ImageSource.gallery),
                ),
                Expanded(
                  child: TextField(
                    controller: _input,
                    minLines: 1,
                    maxLines: 4,
                    decoration: const InputDecoration(
                      hintText: 'اكتب سؤالك...',
                      border: OutlineInputBorder(),
                    ),
                  ),
                ),
                IconButton(
                  icon: const Icon(Icons.send),
                  onPressed: _busy ? null : _send,
                ),
              ],
            ),
          ),
        ],
      );

  Widget _bubble(Msg m) => Align(
        alignment: m.fromUser
            ? AlignmentDirectional.centerStart
            : AlignmentDirectional.centerEnd,
        child: Card(
          color: m.fromUser
              ? Theme.of(context).colorScheme.primaryContainer
              : null,
          child: Padding(
            padding: const EdgeInsets.all(12),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                if (m.image != null) Image.memory(m.image!, height: 180),
                if (m.text.isNotEmpty) SelectableText(m.text),
                if (m.text.isEmpty && !m.fromUser) const Text('...'),
              ],
            ),
          ),
        ),
      );
}
