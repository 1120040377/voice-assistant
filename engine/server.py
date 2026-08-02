"""本地 WebSocket 服务：向外壳/UI 广播引擎状态，并接收外壳下发的控制命令

事件: {"type": "state", "state": "loading|idle|paused|dictation"}
      {"type": "user_text|reply_delta|reply_done|dictation_text", ...}
命令: {"cmd": "set", "key": "dictation_enabled", "value": bool}
      {"cmd": "ask", "text": "..."}（面板发给助手的文字消息）

新客户端连上时立刻补发最近一次状态，外壳重连后图标不会停在旧状态。
"""
import asyncio
import json
import threading


class EventBus:
    def __init__(self):
        self.clients: set = set()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.last_state: dict | None = None

    def emit(self, event: dict):
        """线程安全地向所有已连接客户端广播。"""
        if self.loop is None:
            return
        asyncio.run_coroutine_threadsafe(self._broadcast(event), self.loop)

    def emit_state(self, state: str):
        event = {"type": "state", "state": state}
        self.last_state = event
        self.emit(event)

    @property
    def state(self) -> str | None:
        return self.last_state["state"] if self.last_state else None

    async def _broadcast(self, event: dict):
        dead = set()
        msg = json.dumps(event, ensure_ascii=False)
        for ws in self.clients:
            try:
                await ws.send_text(msg)
            except Exception:
                dead.add(ws)
        self.clients -= dead


def create_app(bus: EventBus, on_command=None):
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect

    app = FastAPI(title="voice-assistant engine")

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        bus.clients.add(ws)
        if bus.last_state is not None:
            await ws.send_text(json.dumps(bus.last_state, ensure_ascii=False))
        try:
            while True:
                raw = await ws.receive_text()
                if on_command is None:
                    continue
                try:
                    on_command(json.loads(raw))
                except Exception as e:
                    print(f"  [外壳命令出错] {e}")
        except WebSocketDisconnect:
            bus.clients.discard(ws)

    @app.get("/health")
    async def health():
        return {"ok": True}

    return app


def start_server(bus: EventBus, host: str, port: int, on_command=None):
    """后台线程跑 uvicorn，bus.loop 指向其事件循环供 emit 投递。"""
    import uvicorn

    server = uvicorn.Server(
        uvicorn.Config(create_app(bus, on_command), host=host, port=port, log_level="warning")
    )

    def run():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        bus.loop = loop
        loop.run_until_complete(server.serve())

    threading.Thread(target=run, daemon=True).start()
