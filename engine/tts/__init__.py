"""TTS 后端工厂"""


def create_tts(cfg: dict):
    backend = cfg["tts"]["backend"]
    if backend == "cosyvoice2":
        from engine.tts.cosyvoice_backend import CosyVoiceTTS
        return CosyVoiceTTS(cfg)
    if backend == "dummy":
        from engine.tts.dummy import DummyTTS
        return DummyTTS(cfg)
    raise ValueError(f"未知 TTS 后端: {backend}")
