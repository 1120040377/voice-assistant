def create_brain(cfg: dict):
    """按 llm.provider 创建大脑：claude（Agent SDK 常驻会话）| deepseek（备胎）。"""
    if cfg["llm"].get("provider", "deepseek") == "claude":
        from engine.brain.claude_brain import ClaudeBrain

        return ClaudeBrain(cfg)
    from engine.brain.agent import Agent

    return Agent(cfg)
