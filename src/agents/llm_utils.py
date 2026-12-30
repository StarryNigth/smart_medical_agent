"""Agent 层 LLM 调用与解析辅助函数（内部工具，非状态契约）。

- ``invoke_text``：通过 ``src.common.llm.get_llm`` 获取 ChatOpenAI 并完成一次对话；
- ``parse_json_object``：从 LLM 输出中稳健提取 JSON 对象（兼容 ```json 代码块）；
- ``format_history``：把 ``AgentState.history`` 格式化为提示词上下文文本。
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from src.common.llm import get_llm

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def invoke_text(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.7,
) -> str:
    """调用 ChatOpenAI 完成一次 system + user 对话，返回纯文本内容。"""
    llm = get_llm(temperature=temperature)
    response = llm.invoke(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    )
    content = getattr(response, "content", response)
    if isinstance(content, list):
        # 多段内容（部分兼容接口返回 list[dict]）
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        content = "".join(parts)
    return str(content or "").strip()


def parse_json_object(text: str) -> Dict[str, Any]:
    """从 LLM 文本输出中解析 JSON 对象；无法解析时抛出 ValueError。"""
    raw = (text or "").strip()
    if not raw:
        raise ValueError("LLM 输出为空")
    # 优先取 ```json ... ``` 代码块
    match = _JSON_FENCE_RE.search(raw)
    if match:
        raw = match.group(1).strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        # 退而求其次：截取首个 { 到最后一个 } 之间的内容
        start = raw.find("{")
        end = raw.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError(f"LLM 输出不是合法 JSON：{raw[:120]}") from None
        parsed = json.loads(raw[start:end + 1])
    if not isinstance(parsed, dict):
        raise ValueError(f"LLM 输出顶层应为 JSON 对象，实际为 {type(parsed).__name__}")
    return parsed


def format_history(
    history: Optional[List[Any]],
    max_turns: int = 6,
) -> str:
    """把多轮历史格式化为提示词文本（仅保留最近 ``max_turns`` 条）。"""
    if not history:
        return "（无历史对话）"
    lines: List[str] = []
    for item in history[-max_turns:]:
        if isinstance(item, dict):
            role = str(item.get("role", "user"))
            content = str(item.get("content", "")).strip()
        else:
            role, content = "user", str(item).strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "（无历史对话）"


__all__ = ["invoke_text", "parse_json_object", "format_history"]
