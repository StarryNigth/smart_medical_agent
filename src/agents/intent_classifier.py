"""意图识别 Agent（TDD §2.1 intent_classifier.py · 纯 LLM 五分类）。

输入：``AgentState.query``（及可选 history 上下文）
输出：``intent``（``IntentType`` 枚举值）+ ``messages`` 执行轨迹

用法::

    from src.agents.intent_classifier import IntentClassifierAgent
    update = IntentClassifierAgent()(state)

    python src/agents/intent_classifier.py   # 模块自测（需可用 LLM）
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

# 让 ``python src/agents/intent_classifier.py`` 从任意工作目录都能 import 项目包
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.llm_utils import format_history, invoke_text, parse_json_object  # noqa: E402
from src.agents.state import AgentState, IntentType  # noqa: E402
from src.common.logger import setup_logger  # noqa: E402

logger = setup_logger("agents.intent_classifier", "agents.log")

_VALID_INTENTS = {item.value for item in IntentType}

SYSTEM_PROMPT = f"""你是一个医疗问诊意图识别专家，负责判断用户当前这句话的意图类型。

意图类型（必须严格从以下五类中选择一个）：
1. {IntentType.APPOINTMENT.value} - 看病挂号：用户描述症状，想知道该挂什么科、去哪个科室就诊
2. {IntentType.MEDICATION.value} - 用药/治疗建议：用户询问治疗方法、吃什么药、药物用法或注意事项
3. {IntentType.KNOWLEDGE.value} - 医学知识：用户咨询疾病、症状、检查等医学概念或科普知识
4. {IntentType.EMERGENCY.value} - 急症：用户描述胸痛、呼吸困难、意识模糊、严重出血等危急症状，需要立即就医
5. {IntentType.GENERAL.value} - 通用对话：问候、闲聊、非医疗相关问题

示例（Few-shot）：
用户："头痛挂什么科？"
输出：{{"intent": "{IntentType.APPOINTMENT.value}", "confidence": 0.97}}
用户："我最近总是头疼，应该去医院哪个科室看看？"
输出：{{"intent": "{IntentType.APPOINTMENT.value}", "confidence": 0.96}}
用户："高血压应该吃什么药？用法用量是多少？"
输出：{{"intent": "{IntentType.MEDICATION.value}", "confidence": 0.95}}
用户："阿司匹林有哪些副作用和禁忌症？"
输出：{{"intent": "{IntentType.MEDICATION.value}", "confidence": 0.92}}
用户："糖尿病是什么病？有哪些分型？"
输出：{{"intent": "{IntentType.KNOWLEDGE.value}", "confidence": 0.94}}
用户："我爸爸突然胸痛、呼吸困难、意识模糊，怎么办？"
输出：{{"intent": "{IntentType.EMERGENCY.value}", "confidence": 0.98}}
用户："你好，今天天气怎么样？"
输出：{{"intent": "{IntentType.GENERAL.value}", "confidence": 0.93}}

要求：
- 只输出一个 JSON 对象，不要输出任何额外文字或 Markdown。
- JSON 格式：{{"intent": "<意图类型>", "confidence": <0~1 之间的小数>}}
- intent 只能是 {" / ".join(sorted(_VALID_INTENTS))} 之一。
- 若用户同时描述危急症状并询问科室，优先判定为 {IntentType.EMERGENCY.value}。"""

# 关键词兜底（LLM 调用失败时使用，保证主链路可用）
_EMERGENCY_KEYWORDS = (
    "胸痛", "呼吸困难", "意识模糊", "意识丧失", "严重出血", "剧烈头痛",
    "突发视力丧失", "癫痫发作", "晕厥", "抽搐", "昏迷", "急救", "120",
)
_APPOINTMENT_KEYWORDS = ("挂什么科", "哪个科", "什么科室", "挂号", "就诊", "看什么科", "去医院")
_MEDICATION_KEYWORDS = ("吃什么药", "用什么药", "用药", "药物", "剂量", "用法用量", "副作用", "禁忌")
_KNOWLEDGE_KEYWORDS = ("是什么", "什么是", "为什么", "怎么回事", "原因", "科普", "介绍")


def _rule_fallback(query: str) -> IntentType:
    """关键词规则兜底意图分类。"""
    text = query or ""
    if any(k in text for k in _EMERGENCY_KEYWORDS):
        return IntentType.EMERGENCY
    if any(k in text for k in _APPOINTMENT_KEYWORDS):
        return IntentType.APPOINTMENT
    if any(k in text for k in _MEDICATION_KEYWORDS):
        return IntentType.MEDICATION
    if any(k in text for k in _KNOWLEDGE_KEYWORDS):
        return IntentType.KNOWLEDGE
    return IntentType.GENERAL


class IntentClassifierAgent:
    """意图识别 Agent（接收 AgentState，LangGraph 节点返回状态更新字典）。"""

    def __call__(self, state: AgentState) -> Dict[str, Any]:
        query = str(state.get("query", "") or "").strip()
        if not query:
            return {
                "intent": IntentType.GENERAL.value,
                "messages": ["意图识别：空问题，兜底为 general"],
            }

        intent = ""
        confidence = 0.0
        try:
            user_prompt = (
                f"历史对话：\n{format_history(state.get('history'))}\n\n"
                f"用户当前问题：{query}\n\n请判断意图并只输出 JSON。"
            )
            content = invoke_text(SYSTEM_PROMPT, user_prompt, temperature=0.0)
            parsed = parse_json_object(content)
            raw_intent = str(parsed.get("intent", "")).strip().lower()
            if raw_intent in _VALID_INTENTS:
                intent = raw_intent
                confidence = float(parsed.get("confidence", 0.0) or 0.0)
                confidence = min(max(confidence, 0.0), 1.0)
            else:
                logger.warning("意图识别返回契约外 intent=%r，使用规则兜底", raw_intent)
        except Exception as exc:  # noqa: BLE001
            logger.warning("意图识别 LLM 调用失败，使用规则兜底：%s", exc)

        if not intent:
            intent = _rule_fallback(query).value
            confidence = 0.5
            message = f"意图识别：{intent}（规则兜底，置信度 {confidence:.2f}）"
        else:
            message = f"意图识别：{intent}（置信度 {confidence:.2f}）"

        return {
            "intent": intent,
            "messages": [message],
        }


# ---------------------------------------------------------------------------
# 模块自测：单独测试意图识别 Agent
# ---------------------------------------------------------------------------
def _self_test() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    agent = IntentClassifierAgent()
    test_cases = [
        ("头痛挂什么科", IntentType.APPOINTMENT.value),
        ("高血压吃什么药", IntentType.MEDICATION.value),
        ("糖尿病是什么病", IntentType.KNOWLEDGE.value),
        ("突然胸痛呼吸困难", IntentType.EMERGENCY.value),
    ]
    failures: List[str] = []
    for query, expected in test_cases:
        update = agent({"query": query, "history": [], "messages": []})
        actual = update.get("intent")
        ok = actual == expected
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] 意图识别：输入={query!r} -> intent={actual!r}（期望 {expected!r}）")
        if not ok:
            failures.append(f"{query} -> {actual}（期望 {expected}）")
    if failures:
        print(f"[FAIL] 意图识别自测失败：{failures}")
        return 1
    print("[OK] 意图识别 Agent 自测通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_test())
