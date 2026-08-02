# voice-assistant

中文语音输入法 + 桌面助手面板。

- **听写**：任意窗口按住 CapsLock 说话，SenseVoice 伪流式识别，字幕条实时预览，
  停顿/松开自动上屏到光标处；双击 CapsLock 锁定长听写。
- **助手面板**：Tauri 托盘弹出面板，文字消息发给 Claude
  （Agent SDK 常驻会话，claude CLI 订阅登录态，可查网/读文件/操作电脑），
  DeepSeek 作备胎（config.yaml `llm.provider` 切换）。

语音播报/唤醒词对话已移除（历史版本见 git 记录）。

## 安装（Windows）

```powershell
uv venv -p 3.11 .venv
uv pip install "torch==2.9.1+cu128" "torchaudio==2.9.1+cu128" --find-links https://mirrors.aliyun.com/pytorch-wheels/cu128/
uv pip install -r requirements.txt
claude /login                            # 大脑走 claude CLI 订阅登录态（须先装 Claude Code）
copy .env.example .env                   # 可选：备胎 DeepSeek 才需要填 key
```

SenseVoice 模型首次运行自动下载。

## 运行

```powershell
.venv\Scripts\python -m engine.main      # 引擎（听写 + 面板问答服务）
shell-tauri\src-tauri\target\debug\dabao-shell.exe   # 托盘外壳（会自动拉起引擎）
```

文本联调（跳过面板）：

```powershell
.venv\Scripts\python scripts\chat_text.py
```

## 结构

```
engine/          核心引擎（常驻进程）
  main.py        主循环：听写音频路由 + 面板问答
  dictation.py   语音输入法（热键/分段识别/注入）
  asr/           SenseVoice 识别
  brain/         大脑：claude_brain（Agent SDK 常驻会话）/ agent（DeepSeek 备胎）
  audio/         麦克风采集 / 提示音播放
  server.py      本地 WebSocket（外壳/UI 接入）
shell-tauri/     Tauri 托盘外壳 + 面板前端（ui/index.html）
scripts/         安装、联调脚本
```
