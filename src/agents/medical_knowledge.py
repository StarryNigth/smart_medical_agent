"""医学知识 Agent（TDD §2.1 medical_knowledge.py · ReAct Agent 自主调用工具）。

实现要点：
- 使用 LangChain v1 ``create_agent`` 构造 ReAct Agent，模型 ``get_llm(0.1)``，
  工具来自 ``src.agents.tools``（search_knowledge_graph / semantic_search / get_medication_info）；
- 系统提示词强制「事实性问题先调工具取证 → 只基于证据作答 → 查不到如实说明」；
- ``__call__(state)`` 只写 ``knowledge_answer`` 与调试 ``messages``（记录实际调用的工具名），
  不写 ``final_answer``；产出继续经 ``safety_checker`` → ``answer_fusion`` 保证免责声明不丢。

用法::

    python src/agents/medical_knowledge.py   # 模块自测（T1：验证工具真被调用）
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

# 让 ``python src/agents/medical_knowledge.py`` 从任意工作目录都能 import 项目包
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain.agents import create_agent  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

from src.agents.llm_utils import format_history  # noqa: E402
from src.agents.state import AgentState  # noqa: E402
from src.agents.tools import (  # noqa: E402
    AGENT_TOOLS,
    TOOL_NAMES,
    get_medication_info,
    search_knowledge_graph,
    semantic_search,
)
from src.common.llm import get_llm  # noqa: E402
from src.common.logger import setup_logger  # noqa: E402

logger = setup_logger("agents.medical_knowledge", "agents.log")

SYSTEM_PROMPT = f"""你是一个医学科普专家，可以调用工具查询医学知识图谱与向量知识库。

可用工具：
- search_knowledge_graph(entity)：按疾病名或症状名精确查询知识图谱（症状、就诊科室、常用药物、相关疾病；查不到疾病再按症状反查疾病）；
- semantic_search(query)：对医学知识库做语义检索，返回语义最相近的实体；
- get_medication_info(name)：查询某种药物的类别、副作用、禁忌症、用法用量与药物相互作用。

必须遵守的规则：
1. 回答任何事实性问题（疾病症状、就诊科室、药物信息、禁忌等）之前，必须先调用至少一个工具取证；提到具体疾病/症状/药物名时优先用 search_knowledge_graph 或 get_medication_info，问法模糊或精确查询无果时再用 semantic_search。
2. 只基于工具返回的内容作答；如果工具返回"未找到"或"查询失败"，必须如实说明暂未查到相关信息，禁止编造疾病、药物、剂量或检查结论。
3. 使用通俗易懂的中文，结构清晰、简洁实用。
4. 涉及用药时必须提醒"请遵医嘱用药"，不得给出具体剂量处方。
5. 不要自行添加免责声明（系统会统一添加）。"""

_react_agent = None
_react_lock = threading.Lock()


def get_react_agent():
    """懒创建并缓存 ReAct Agent（LangChain v1 create_agent）。"""
    global _react_agent
    if _react_agent is None:
        with _react_lock:
            if _react_agent is None:
                _react_agent = create_agent(
                    model=get_llm(0.1),
                    tools=[search_knowledge_graph, semantic_search, get_medication_info],
                    system_prompt=SYSTEM_PROMPT,
                )
    return _react_agent


def _extract_ai_text(message: Any) -> str:
    """提取 AIMessage 文本（兼容 ``.text`` 与 ``content`` 为 str / 内容块列表）。"""
    text = getattr(message, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, dict):
                parts.append(str(block.get("text") or block.get("content") or ""))
            else:
                parts.append(str(block))
        return "".join(parts).strip()
    return str(content or "").strip()


def _is_ai_message(message: Any) -> bool:
    return isinstance(message, AIMessage) or getattr(message, "type", "") == "ai"


class MedicalKnowledgeAgent:
    """医学知识 Agent（ReAct：自主调用图谱 / 向量 / 药物工具）。"""

    def __call__(self, state: AgentState) -> Dict[str, Any]:
        query = str(state.get("query", "") or "").strip()
        if not query:
            return {
                "knowledge_answer": "",
                "messages": ["医学知识：ReAct 未调用工具（空问题）"],
            }

        prompt = (
            f"历史对话：\n{format_history(state.get('history'))}\n\n"
            f"用户问题：{query}\n\n"
            "请先调用工具查询证据，再基于工具返回内容作答。"
        )

        try:
            agent = get_react_agent()
            res = agent.invoke({"messages": [HumanMessage(content=prompt)]})
            messages = res.get("messages") if isinstance(res, dict) else []
            messages = list(messages or [])

            # 最终回答 = 最后一条 AIMessage 的文本
            answer = ""
            for msg in reversed(messages):
                if _is_ai_message(msg):
                    answer = _extract_ai_text(msg)
                    if answer:
                        break

            # 工具轨迹 = 各 AIMessage 的 tool_calls（list of {name, args, id}）
            tool_calls: List[Dict[str, Any]] = []
            for msg in messages:
                if not _is_ai_message(msg):
                    continue
                for call in getattr(msg, "tool_calls", None) or []:
                    if isinstance(call, dict):
                        tool_calls.append(call)

            called_names: List[str] = []
            for call in tool_calls:
                name = str(call.get("name") or "").strip()
                if name and name not in called_names:
                    called_names.append(name)

            if not answer:
                answer = "抱歉，知识库暂时无法给出明确回答，建议咨询专业医生。"
            if called_names:
                debug_msg = (
                    f"医学知识：ReAct 调用工具 {called_names}"
                    f"（共 {len(tool_calls)} 次；可用工具 {TOOL_NAMES}）"
                )
            else:
                debug_msg = "医学知识：ReAct 完成（未调用工具）"
            return {"knowledge_answer": answer, "messages": [debug_msg]}
        except Exception as exc:  # noqa: BLE001
            logger.warning("医学知识 ReAct 调用失败，返回兜底回答：%s", exc)
            return {
                "knowledge_answer": (
                    "抱歉，医学知识查询服务暂时不可用，无法检索到可靠信息。"
                    "具体健康问题请咨询专业医生，切勿自行用药。"
                ),
                "messages": [f"医学知识：ReAct 调用失败（{exc}）"],
            }


# ---------------------------------------------------------------------------
# 模块自测（T1：直接调用节点，断言工具真被调用）
# ---------------------------------------------------------------------------
def _self_test() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass

    agent = MedicalKnowledgeAgent()
    query = "高血压有哪些常见症状？应该挂什么科？"
    update = agent({"query": query, "history": []})
    answer = str(update.get("knowledge_answer") or "")
    debug_messages = [str(m) for m in (update.get("messages") or [])]
    expected_tools = {"get_medication_info", "search_knowledge_graph", "semantic_search"}

    print("=" * 70)
    print("T1 医学知识 ReAct 节点单测")
    print("=" * 70)
    print(f"输入：{query}")
    print(f"调试 messages：{debug_messages}")
    print(f"knowledge_answer 节选：{answer[:200].replace(chr(10), ' ')}")

    used_expected_tool = False
    for msg in debug_messages:
        for name in expected_tools:
            if name in msg and "未调用工具" not in msg:
                used_expected_tool = True
    ok = bool(answer) and used_expected_tool
    print(f"\n[{'PASS' if ok else 'FAIL'}] T1 工具真被调用（命中 {sorted(expected_tools)} 之一）")
    if not ok:
        print("[FAIL] T1 失败：ReAct 未调用预期工具或回答为空")
        return 1
    print("[OK] T1 通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_test())
