"""症状检测 Agent（TDD §2.1 symptom_detector.py · 纯 LLM 结构化输出）。

输入：``AgentState.query``
输出：``symptoms`` / ``severity`` / ``is_emergency`` / ``needs_clarification`` / ``messages``

严重程度值域来自 ``schema.SeverityLevel``（low / medium / high，R1）；若 LLM 输出了
"emergency"，统一归一为 ``high`` 并置 ``is_emergency=True``。急症关键词同时走
确定性规则检查（不依赖 LLM 是否召回），确保安全兜底。

用法::

    from src.agents.symptom_detector import SymptomDetectorAgent
    update = SymptomDetectorAgent()(state)

    python src/agents/symptom_detector.py   # 模块自测（需可用 LLM）
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

# 让 ``python src/agents/symptom_detector.py`` 从任意工作目录都能 import 项目包
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.llm_utils import invoke_text, parse_json_object  # noqa: E402
from src.agents.state import AgentState  # noqa: E402
from src.common.logger import setup_logger  # noqa: E402
from src.knowledge_graph.schema import SeverityLevel  # noqa: E402

logger = setup_logger("agents.symptom_detector", "agents.log")

# 急症关键词（TDD §6.2；safety_checker 亦引用同一口径）
EMERGENCY_SYMPTOMS = (
    "胸痛", "呼吸困难", "意识模糊", "意识丧失", "严重出血",
    "剧烈头痛", "突发视力丧失", "癫痫发作", "晕厥", "抽搐", "昏迷",
)

_VALID_SEVERITIES = {item.value for item in SeverityLevel}

# 规则兜底用常见症状词表
_COMMON_SYMPTOMS = (
    "头痛", "头疼", "头晕", "发热", "发烧", "咳嗽", "咳痰", "乏力", "恶心", "呕吐",
    "腹痛", "肚子痛", "腹泻", "便秘", "胸闷", "心悸", "气短", "呼吸困难", "胸痛",
    "关节痛", "肌肉酸痛", "皮疹", "瘙痒", "失眠", "食欲不振", "咽痛", "鼻塞", "流涕",
    "视物模糊", "耳鸣", "水肿", "盗汗", "畏寒", "寒战", "意识模糊", "意识丧失",
    "严重出血", "剧烈头痛", "突发视力丧失", "癫痫发作", "晕厥", "抽搐",
)

SYSTEM_PROMPT = f"""你是一个症状分析专家，负责从用户的中文描述中提取症状并评估严重程度。

任务：
1. 提取用户描述中出现的所有症状，放入 symptoms 列表（使用规范的中文医学症状词，如"头痛""头晕"）。
2. 判断严重程度 severity，只能是以下三个值之一：{SeverityLevel.LOW.value} / {SeverityLevel.MEDIUM.value} / {SeverityLevel.HIGH.value}：
   - {SeverityLevel.LOW.value}：轻微、短暂、不影响日常活动
   - {SeverityLevel.MEDIUM.value}：明显不适、持续存在或影响生活
   - {SeverityLevel.HIGH.value}：症状严重、进行性加重或伴随危险信号
3. 判断是否为急症 is_emergency（true / false）。只要描述或症状中出现以下急症关键词之一，必须置为 true：
   {"、".join(EMERGENCY_SYMPTOMS)}
   急症时 severity 应置为 {SeverityLevel.HIGH.value}。
4. 判断是否需要追问 needs_clarification（true / false）：
   - 用户没有描述任何具体症状或信息过少无法判断时，置为 true；
   - 否则为 false。

示例：
用户："我最近头痛、头晕"
输出：{{"symptoms": ["头痛", "头晕"], "severity": "{SeverityLevel.MEDIUM.value}", "is_emergency": false, "needs_clarification": false}}
用户："突然胸痛，呼吸困难，还冒冷汗"
输出：{{"symptoms": ["胸痛", "呼吸困难", "冷汗"], "severity": "{SeverityLevel.HIGH.value}", "is_emergency": true, "needs_clarification": false}}
用户："我不舒服"
输出：{{"symptoms": [], "severity": "{SeverityLevel.LOW.value}", "is_emergency": false, "needs_clarification": true}}

要求：
- 只输出一个 JSON 对象，不要输出任何额外文字或 Markdown。
- JSON 格式：{{"symptoms": ["..."], "severity": "...", "is_emergency": true/false, "needs_clarification": true/false}}"""


def _dedupe(items: List[str]) -> List[str]:
    result: List[str] = []
    for item in items:
        text = str(item).strip()
        if text and text not in result:
            result.append(text)
    return result


def _normalize_severity(raw: Any, is_emergency: bool) -> str:
    """把 LLM 严重程度归一为 SeverityLevel 值域。"""
    value = str(raw or "").strip().lower()
    if value == "emergency":
        return SeverityLevel.HIGH.value
    if value in _VALID_SEVERITIES:
        return value
    return SeverityLevel.HIGH.value if is_emergency else SeverityLevel.LOW.value


def _rule_fallback(query: str) -> Dict[str, Any]:
    """LLM 失败时的规则兜底：按常见症状词表抽取 + 急症关键词检测。"""
    symptoms = [s for s in _COMMON_SYMPTOMS if s in query]
    symptoms = _dedupe(symptoms)
    is_emergency = any(k in query for k in EMERGENCY_SYMPTOMS) or any(
        s in EMERGENCY_SYMPTOMS for s in symptoms
    )
    if is_emergency:
        severity = SeverityLevel.HIGH.value
    elif symptoms:
        severity = SeverityLevel.MEDIUM.value
    else:
        severity = SeverityLevel.LOW.value
    needs_clarification = not symptoms and not is_emergency
    return {
        "symptoms": symptoms,
        "severity": severity,
        "is_emergency": is_emergency,
        "needs_clarification": needs_clarification,
    }


class SymptomDetectorAgent:
    """症状检测 Agent（纯 LLM 结构化输出 + 急症规则兜底）。"""

    def __call__(self, state: AgentState) -> Dict[str, Any]:
        query = str(state.get("query", "") or "").strip()
        parsed: Dict[str, Any] = {}
        used_fallback = False

        if query:
            try:
                content = invoke_text(
                    SYSTEM_PROMPT,
                    f"用户描述：{query}\n\n请提取症状并只输出 JSON。",
                    temperature=0.0,
                )
                parsed = parse_json_object(content)
            except Exception as exc:  # noqa: BLE001
                logger.warning("症状检测 LLM 调用失败，使用规则兜底：%s", exc)
                used_fallback = True

        if used_fallback or not parsed:
            result = _rule_fallback(query)
        else:
            raw_symptoms = parsed.get("symptoms") or []
            if not isinstance(raw_symptoms, list):
                raw_symptoms = [str(raw_symptoms)]
            symptoms = _dedupe([str(s) for s in raw_symptoms])

            is_emergency = bool(parsed.get("is_emergency", False))
            # 确定性急症检查：LLM 漏检时由关键词兜底
            if not is_emergency:
                is_emergency = any(k in query for k in EMERGENCY_SYMPTOMS) or any(
                    s in EMERGENCY_SYMPTOMS for s in symptoms
                )

            severity = _normalize_severity(parsed.get("severity"), is_emergency)
            if is_emergency:
                severity = SeverityLevel.HIGH.value

            needs_clarification = bool(parsed.get("needs_clarification", False))
            if not symptoms and not is_emergency and not query:
                needs_clarification = True

            result = {
                "symptoms": symptoms,
                "severity": severity,
                "is_emergency": is_emergency,
                "needs_clarification": needs_clarification,
            }

        symptoms = result["symptoms"]
        message = (
            f"症状检测：{symptoms}（严重程度：{result['severity']}，"
            f"急症：{'是' if result['is_emergency'] else '否'}）"
        )
        if used_fallback:
            message += "（规则兜底）"

        return {
            **result,
            "messages": [message],
        }


# ---------------------------------------------------------------------------
# 模块自测：单独测试症状检测 Agent
# ---------------------------------------------------------------------------
def _self_test() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    agent = SymptomDetectorAgent()
    failures: List[str] = []

    update = agent({"query": "我最近头痛、头晕", "history": [], "messages": []})
    symptoms = update.get("symptoms") or []
    severity = update.get("severity")
    print(f"[{'PASS' if symptoms else 'FAIL'}] 症状检测：输入='我最近头痛、头晕' -> symptoms={symptoms}, severity={severity}")
    if not symptoms:
        failures.append("未提取到症状")
    if "头痛" not in symptoms:
        failures.append(f"症状缺少'头痛'：{symptoms}")
    if severity not in _VALID_SEVERITIES:
        failures.append(f"severity 不在契约值域：{severity}")

    emergency = agent({"query": "突然胸痛、呼吸困难", "history": [], "messages": []})
    print(f"[{'PASS' if emergency.get('is_emergency') else 'FAIL'}] 急症检测：输入='突然胸痛、呼吸困难' -> is_emergency={emergency.get('is_emergency')}, severity={emergency.get('severity')}")
    if not emergency.get("is_emergency"):
        failures.append("急症未识别")
    if emergency.get("severity") != SeverityLevel.HIGH.value:
        failures.append(f"急症 severity 应为 high，实际 {emergency.get('severity')}")

    if failures:
        print(f"[FAIL] 症状检测自测失败：{failures}")
        return 1
    print("[OK] 症状检测 Agent 自测通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_test())
