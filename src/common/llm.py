"""LLM 客户端封装模块。

``get_llm()`` 根据 ``config.settings`` 创建 ``ChatOpenAI`` 实例，并按 temperature
缓存单例，避免重复创建连接。
"""

import threading
from typing import Dict

from langchain_openai import ChatOpenAI

from config.settings import settings

_llm_cache: Dict[float, ChatOpenAI] = {}
_lock = threading.Lock()


def get_llm(temperature: float = 0.7) -> ChatOpenAI:
    """获取 LLM 客户端（单例）。

    Args:
        temperature: 采样温度，默认 0.7。相同 temperature 复用同一实例。

    Returns:
        配置好的 ``ChatOpenAI`` 实例。
    """
    with _lock:
        llm = _llm_cache.get(temperature)
        if llm is None:
            llm = ChatOpenAI(
                api_key=settings.model_api_key,
                base_url=settings.model_base_url,
                model=settings.model_name,
                temperature=temperature,
            )
            _llm_cache[temperature] = llm
        return llm


def reset_llm() -> None:
    """清空 LLM 客户端缓存（测试或切换配置时使用）。"""
    with _lock:
        _llm_cache.clear()


__all__ = ["get_llm", "reset_llm"]
