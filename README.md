# voice-assistant

中文语音助手：唤醒词 → 语音识别 → Claude 对话/干活 → 情绪化语音播报。
本地开源模型（SenseVoice / CosyVoice 2 / sherpa-onnx / silero-vad）+
大脑走 Claude Agent SDK 常驻会话（claude CLI 订阅登录态，可查网/读文件/操作电脑），
DeepSeek 作备胎（config.yaml `llm.provider` 切换）。

## 安装（Windows）

```powershell
uv venv -p 3.11 .venv
uv pip install "torch==2.9.1+cu128" "torchaudio==2.9.1+cu128" --find-links https://mirrors.aliyun.com/pytorch-wheels/cu128/
uv pip install -r requirements.txt
# CosyVoice（TTS）
git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git
uv pip install -r requirements-cosyvoice.txt
python scripts/download_models.py
claude /login                            # 大脑走 claude CLI 订阅登录态（须先装 Claude Code）
copy .env.example .env                   # 可选：备胎 DeepSeek 才需要填 key
```

macOS 相同，torch 装默认 index（自带 MPS）。

## 运行

```powershell
.venv\Scripts\python -m engine.main     # 阶段1：按键说话
```

冒烟测试：

```powershell
.venv\Scripts\python scripts\asr_smoke.py    # 录音 → 识别
.venv\Scripts\python scripts\tts_smoke.py    # 三种情绪合成到 outputs/
```

## 结构

```
engine/          核心引擎（常驻进程）
  main.py        状态机主循环
  asr/           SenseVoice 识别
  brain/         大脑：claude_brain（Agent SDK 常驻会话）/ agent（DeepSeek 备胎）
  tts/           CosyVoice 2（instruct 情绪合成），可替换后端
  audio/         采集/播放
  vad.py         silero-vad 断句（阶段2）
  wakeword.py    sherpa-onnx 中文唤醒词（阶段2）
  server.py      本地 WebSocket（外壳/UI 接入用）
scripts/         安装、模型下载、冒烟测试
```
