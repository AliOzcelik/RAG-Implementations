from __future__ import annotations

import importlib.util
import sys
import types


def install_langchain_vertexai_shim() -> None:
    """Provide a removed LangChain Community import path expected by some RAGAS builds."""
    module_name = "langchain_community.chat_models.vertexai"
    if module_name in sys.modules or importlib.util.find_spec(module_name) is not None:
        return

    shim = types.ModuleType(module_name)

    class ChatVertexAI:  # pragma: no cover - compatibility placeholder only
        pass

    shim.ChatVertexAI = ChatVertexAI
    sys.modules[module_name] = shim
