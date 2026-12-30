"""答案融合 Agent（TDD §2.1 answer_fusion.py · 整合各 Agent 输出生成最终回答）。

流程：
1. 汇总状态中的意图 / 症状 / 推荐科室 / 药物信息 / 医学知识 / 就医建议 / 安全警告；
2. LLM（医疗客服）生成连贯、专业、结构清晰的回答；
3. 确定性保障（不依赖 LLM 自觉）：
   - 急症警告必须出现在回答开头；
   - 免责声明必须由代码追加在回答末尾；
4. LLM 失败时按确定性模板拼装兜底回答。

输入：完整 ``AgentState``
输出：``final_answer`` / ``messages``

用法::

    python src/agents/answer_fusion.py   # 模块自测
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

# 让 ``python src/agents/answer_fusion.py`` 从任意工作目录都能 import 项目包
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.llm_utils import format_history, invoke_text  # noqa: E402
from src.agents.state import AgentState  # noqa: E402
from src.common.logger import setup_logger  # noqa: E402

logger = setup_logger("agents.answer_fusion", "agents.log")

SYSTEM_PROMPT = """你是一个专业、温和的医疗客服，负责把各医疗 Agent 的分析结果整合成一段连贯、易懂的最终回答。

要求：
1. 使用 Markdown 分节组织（如：症状分析、推荐科室、用药参考、医学知识、就医建议、温馨提示），只保留与用户问题相关的部分；
2. 所有医学事实必须来自提供的上下文，不得编造疾病、药物、剂量或检查结论；
3. 如上下文包含急症警告，必须原样放在回答最开头，不得弱化；
4. 如上下文包含用药提醒，必须保留「请遵医嘱用药、咨询医生或药师」的提示；
5. 不要在回答末尾自行编写免责声明，系统会统一追加；
6. 语言温和、简洁、专业，避免机械罗列空字段。"""


def _stringify_medications(medications: List[Dict[str, Any]]) -> str:
    """把药物列表整理成提示词文本。"""
    lines: List[str] = []
    for med in medications:
        if not isinstance(med, dict):
            lines.append(f"- {med}")
            continue
        name = med.get("name", "")
        parts = [f"- **{name}**"]
        if med.get("category"):
            parts.append(f"分类：{med['category']}")
        if med.get("usage"):
            parts.append(f"用法用量：{med['usage']}")
        if med.get("side_effects"):
            parts.append(f"副作用：{med['side_effects']}")
        if med.get("contraindications"):
            parts.append(f"禁忌症：{med['contraindications']}")
        if med.get("interactions"):
            parts.append(f"相互作用：{json.dumps(med['interactions'], ensure_ascii=False)}")
        if med.get("notice"):
            parts.append(f"提示：{med['notice']}")
        lines.append("；".join(parts))
    return "\n".join(lines)


def _build_context_text(state: AgentState) -> str:
    """把状态内容整理成答案融合提示词上下文。"""
    sections: List[str] = []
    sections.append(f"用户问题：{state.get('query', '')}")
    if state.get("intent"):
        sections.append(f"意图：{state.get('intent')}")
    if state.get("symptoms"):
        sections.append(
            f"症状：{'、'.join(str(s) for s in state.get('symptoms') or [])}"
            f"（严重程度：{state.get('severity') or '未知'}）"
        )
    if state.get("departments"):
        sections.append(f"推荐科室：{'、'.join(str(d) for d in state.get('departments') or [])}")
    if state.get("medications"):
        sections.append("药物信息：\n" + _stringify_medications(state.get("medications") or []))
    if state.get("knowledge_answer"):
        sections.append(f"医学知识回答：\n{state.get('knowledge_answer')}")
    if state.get("advice"):
        sections.append(
            "就医建议：\n" + "\n".join(f"- {a}" for a in state.get("advice") or [])
        )
    if state.get("warnings"):
        sections.append("安全警告：\n" + "\n".join(str(w) for w in state.get("warnings") or []))
    return "\n\n".join(sections)


def _fallback_answer(state: AgentState) -> str:
    """LLM 失败时的确定性拼装回答。"""
    parts: List[str] = []
    emergency = [str(w) for w in (state.get("warnings") or []) if "紧急" in str(w)]
    if emergency:
        parts.append("\n\n".join(emergency))

    symptoms = state.get("symptoms") or []
    if symptoms:
        parts.append(
            f"**症状分析**：您描述的症状包括 {'、'.join(str(s) for s in symptoms)}，"
            f"严重程度评估为 {state.get('severity') or '未知'}。"
        )
    departments = state.get("departments") or []
    if departments:
        parts.append(
            "**推荐科室**：建议优先就诊 "
            + "、".join(str(d) for d in departments)
            + "。"
        )
    medications = state.get("medications") or []
    if medications:
        med_lines = []
        for med in medications:
            if isinstance(med, dict):
                med_lines.append(
                    f"- **{med.get('name', '')}**：用法用量：{med.get('usage', '请遵医嘱')}；"
                    f"副作用：{med.get('side_effects', '请咨询医生或药师')}；"
                    f"禁忌症：{med.get('contraindications', '请咨询医生或药师')}。"
                    f"{med.get('notice', '')}"
                )
        parts.append("**用药参考**：\n" + "\n".join(med_lines))
    if state.get("knowledge_answer"):
        parts.append(f"**医学知识**：\n{state.get('knowledge_answer')}")
    advice = state.get("advice") or []
    if advice:
        parts.append("**就医建议**：\n" + "\n".join(f"- {a}" for a in advice))

    other_warnings = [
        str(w) for w in (state.get("warnings") or []) if "紧急" not in str(w)
    ]
    if other_warnings:
        parts.append("**重要提醒**：\n" + "\n".join(other_warnings))

    if not parts:
        parts.append("感谢您的咨询，请补充更详细的症状或问题描述，以便为您提供更准确的参考。")
    return "\n\n".join(parts)


class AnswerFusionAgent:
    """答案融合 Agent（LLM 整合 + 确定性安全拼装）。"""

    def __call__(self, state: AgentState) -> Dict[str, Any]:
        warnings = [str(w) for w in (state.get("warnings") or [])]
        disclaimers = [str(d) for d in (state.get("disclaimers") or [])]
        context_text = _build_context_text(state)
        history_text = format_history(state.get("history"))

        answer = ""
        used_fallback = False
        try:
            user_prompt = (
                f"历史对话：\n{history_text}\n\n"
                f"各 Agent 输出上下文：\n{context_text}\n\n"
                "请整合以上信息生成最终回答（不要自行添加免责声明）。"
            )
            answer = invoke_text(SYSTEM_PROMPT, user_prompt, temperature=0.4)
        except Exception as exc:  # noqa: BLE001
            logger.warning("答案融合 LLM 调用失败，使用确定性拼装：%s", exc)
            answer = _fallback_answer(state)
            used_fallback = True

        if not answer.strip():
            answer = _fallback_answer(state)
            used_fallback = True

        # 确定性保障 1：急症警告置顶
        emergency_warnings = [w for w in warnings if "紧急" in w]
        for warning in emergency_warnings:
            if warning not in answer:
                answer = f"{warning}\n\n{answer}"
        # 其他警告（如用药提醒）若 LLM 遗漏则补在免责声明之前
        missing_warnings = [w for w in warnings if w not in answer]
        if missing_warnings:
            answer = answer.rstrip() + "\n\n**重要提醒**：\n" + "\n".join(missing_warnings)

        # 确定性保障 2：免责声明必须在末尾（代码强制追加）
        if disclaimers:
            footer = "\n\n".join(disclaimers)
            if not answer.rstrip().endswith(disclaimers[-1]):
                answer = answer.rstrip() + "\n\n---\n\n" + footer

        message = "答案融合：完成" + ("（确定性拼装兜底）" if used_fallback else "")
        return {
            "final_answer": answer,
            "messages": [message],
        }


# ---------------------------------------------------------------------------
# 模块自测（LLM / 兜底 + 免责声明末尾保障）
# ---------------------------------------------------------------------------
def _self_test() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    from src.agents.safety_checker import DISCLAIMER

    agent = AnswerFusionAgent()
    state: AgentState = {
        "query": "我最近头痛、头晕，挂什么科",
        "intent": "appointment",
        "symptoms": ["头痛", "头晕"],
        "severity": "medium",
        "departments": ["神经内科"],
        "advice": ["记录头痛发作频率和时间"],
        "disclaimers": [DISCLAIMER],
        "warnings": [],
        "history": [],
        "messages": [],
    }
    update = agent(state)
    answer = update.get("final_answer") or ""
    print(f"最终回答节选：\n{answer[:300]}...")
    ok = bool(answer) and answer.rstrip().endswith(DISCLAIMER)
    print(f"[{'PASS' if ok else 'FAIL'}] 免责声明位于回答末尾")
    if not ok:
        return 1
    print("[OK] 答案融合 Agent 自测通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_test())
