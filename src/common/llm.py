"""LLM 客户端封装模块。

``get_llm()`` 根据 ``config.settings`` 创建 ``ChatOpenAI`` 实例，并按 temperature
缓存单例，避免重复创建连接。

``get_extract_llm()`` 专供实体/关系抽取使用：
- ``.env`` 填了 ``EXTRACTION_MODEL_BASE_URL`` + ``EXTRACTION_MODEL_NAME`` → 走本地/专用模型；
- 否则回退主 LLM（``MODEL_*``）；温度取 ``settings.extraction_temperature``（默认 0.0）。
"""

import threading
from typing import Dict, Optional

from langchain_openai import ChatOpenAI

from config.settings import settings

_llm_cache: Dict[float, ChatOpenAI] = {}
_extract_llm: Optional[ChatOpenAI] = None
_lock = threading.RLock()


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


def get_extract_llm() -> ChatOpenAI:
    """获取实体/关系抽取专用 LLM 客户端（单例，temperature 默认 0.0）。

    ``EXTRACTION_MODEL_*`` 三项配置齐全时使用抽取专用模型（如自部署 vLLM），
    否则回退主 LLM（``MODEL_*``）。所有配置均来自 ``.env`` / 系统环境变量。
    """
    global _extract_llm
    with _lock:
        if _extract_llm is None:
            base_url = (settings.extraction_model_base_url or "").strip()
            model_name = (settings.extraction_model_name or "").strip()
            api_key = (
                (settings.extraction_model_api_key or "").strip()
                or settings.model_api_key
            )
            if base_url and model_name:
                _extract_llm = ChatOpenAI(
                    api_key=api_key,
                    base_url=base_url,
                    model=model_name,
                    temperature=settings.extraction_temperature,
                )
            else:
                _extract_llm = get_llm(temperature=settings.extraction_temperature)
        return _extract_llm


def reset_llm() -> None:
    """清空 LLM 客户端缓存（测试或切换配置时使用）。"""
    global _extract_llm
    with _lock:
        _llm_cache.clear()
        _extract_llm = None


__all__ = ["get_llm", "get_extract_llm", "reset_llm"]
