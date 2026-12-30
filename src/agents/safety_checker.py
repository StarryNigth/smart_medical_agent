"""安全检查 Agent（TDD §2.1 / §6 · 纯规则，零 LLM 调用）。

强制规则（不依赖 LLM，必须始终生效）：
1. 强制添加免责声明 ``DISCLAIMER``（TDD §6.1）；
2. 急症检测：症状 / 原问题命中急症关键词或上游已置 ``is_emergency`` → 追加紧急警告；
3. 用药提醒：意图为用药或存在药物列表时，强制追加「遵医嘱 / 咨询药师」提醒；
   相互作用由工具层诚实声明（TDD §6.3：查不到 ≠ 没有相互作用）；
4. 特殊人群提示：识别孕妇 / 儿童 / 老人相关表述并追加提示。

输入：``AgentState.query`` / ``symptoms`` / ``intent`` / ``is_emergency`` / ``medications``
输出：``disclaimers`` / ``warnings`` / ``messages``（急症时同步置 ``is_emergency``）

用法::

    python src/agents/safety_checker.py   # 模块自测（零 LLM）
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

# 让 ``python src/agents/safety_checker.py`` 从任意工作目录都能 import 项目包
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.state import AgentState, IntentType  # noqa: E402

# TDD §6.1 强制免责声明（唯一主人 = safety_checker.py）
DISCLAIMER = (
    "🔴 **重要声明**：本建议仅供参考，不能替代专业医疗诊断。"
    "身体不适一定要去正规医院找医生看病，千万不要自行用药或治疗！"
    "如有紧急情况，请立即就医或拨打急救电话（120）。"
)

# TDD §6.2 急症症状列表
EMERGENCY_SYMPTOMS = (
    "胸痛", "呼吸困难", "意识模糊", "意识丧失", "严重出血",
    "剧烈头痛", "突发视力丧失", "癫痫发作", "晕厥", "抽搐", "昏迷",
)

EMERGENCY_WARNING = (
    "🚨 **紧急提醒**：您描述的症状可能是急症表现，请立即就医或拨打急救电话（120）！"
    "在等待救援或前往医院途中，请保持安静休息，不要自行驾车，也不要随意服药。"
)

MEDICATION_REMINDER = (
    "💊 **用药提醒**：请严格遵医嘱用药，具体用法、用量与疗程以医生处方和药品说明书为准，"
    "用药前请咨询医生或药师。本系统未内置完整药物相互作用库，"
    "联合用药风险请以药师或权威药物数据库为准。"
)

# 特殊人群关键词 → 提示语
SPECIAL_POPULATION_RULES: Dict[str, tuple] = {
    "孕妇/哺乳期": ("孕妇", "怀孕", "孕期", "妊娠", "哺乳", "喂奶", "备孕"),
    "儿童": ("儿童", "小孩", "孩子", "婴儿", "宝宝", "幼儿", "新生儿"),
    "老年人": ("老人", "老年", "高龄", "年长", "爷爷", "奶奶"),
}

DEFAULT_PRE_ADVICE = "如有任何疑虑，请以线下正规医院医生的面诊意见为准。"


def check_emergency(state: AgentState) -> bool:
    """检查是否包含急症症状（上游标记或关键词命中）。"""
    if state.get("is_emergency"):
        return True
    query = str(state.get("query", "") or "")
    symptoms = [str(s) for s in (state.get("symptoms") or [])]
    if any(keyword in query for keyword in EMERGENCY_SYMPTOMS):
        return True
    return any(any(keyword in symptom for keyword in EMERGENCY_SYMPTOMS) for symptom in symptoms)


def detect_special_populations(query: str) -> List[str]:
    """识别查询中提及的特殊人群类别。"""
    found: List[str] = []
    for label, keywords in SPECIAL_POPULATION_RULES.items():
        if any(keyword in query for keyword in keywords):
            found.append(label)
    return found


def build_special_disclaimer(populations: List[str]) -> str:
    """生成特殊人群提示文本。"""
    joined = "、".join(populations)
    return (
        f"⚠️ **特殊人群提示**（{joined}）：{joined}的用药、检查与治疗需格外谨慎，"
        "请务必先咨询专科医生或药师，切勿自行用药或采用网络偏方。"
    )


class SafetyCheckerAgent:
    """安全检查 Agent（纯规则：免责声明 / 急症警告 / 用药提醒 / 特殊人群）。"""

    def __call__(self, state: AgentState) -> Dict[str, Any]:
        query = str(state.get("query", "") or "")
        existing_disclaimers = [str(x) for x in (state.get("disclaimers") or [])]
        existing_warnings = [str(x) for x in (state.get("warnings") or [])]

        disclaimers: List[str] = []
        warnings: List[str] = []
        messages: List[str] = []

        # 1) 强制免责声明（始终添加，不依赖 LLM）
        if DISCLAIMER not in existing_disclaimers:
            disclaimers.append(DISCLAIMER)

        # 2) 特殊人群提示
        populations = detect_special_populations(query)
        if populations:
            special = build_special_disclaimer(populations)
            if special not in existing_disclaimers:
                disclaimers.append(special)
            messages.append(f"安全检查：识别到特殊人群（{'、'.join(populations)}）")

        # 3) 急症检测与紧急警告
        emergency = check_emergency(state)
        if emergency and EMERGENCY_WARNING not in existing_warnings:
            warnings.append(EMERGENCY_WARNING)
        if emergency:
            messages.append("安全检查：识别到急症信号，已追加紧急警告")

        # 4) 用药提醒（用药意图 / 存在药物列表）
        medications = state.get("medications") or []
        intent = str(state.get("intent", "") or "")
        if (intent == IntentType.MEDICATION.value or medications) and (
            MEDICATION_REMINDER not in existing_warnings
        ):
            warnings.append(MEDICATION_REMINDER)
            messages.append("安全检查：检测到用药意图/药物列表，已追加遵医嘱与药师提醒")

        messages.insert(0, "安全检查：已强制添加免责声明")

        update: Dict[str, Any] = {
            "disclaimers": disclaimers,
            "warnings": warnings,
            "messages": messages,
        }
        if emergency:
            update["is_emergency"] = True
        return update


# ---------------------------------------------------------------------------
# 模块自测（零 LLM）
# ---------------------------------------------------------------------------
def _self_test() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    agent = SafetyCheckerAgent()
    failures: List[str] = []

    # 1) 强制免责声明
    update = agent({"query": "我有点头痛", "history": [], "messages": []})
    if DISCLAIMER not in (update.get("disclaimers") or []):
        failures.append("未强制添加免责声明")
    print(f"[{'PASS' if DISCLAIMER in (update.get('disclaimers') or []) else 'FAIL'}] 免责声明强制添加")

    # 2) 急症警告
    update = agent({"query": "我突然胸痛、呼吸困难", "history": [], "messages": []})
    has_emergency = any("紧急" in w for w in (update.get("warnings") or []))
    if not has_emergency:
        failures.append("急症未发出紧急警告")
    print(f"[{'PASS' if has_emergency else 'FAIL'}] 急症紧急警告")

    # 3) 用药提醒（意图=medication）
    update = agent({
        "query": "高血压吃什么药",
        "intent": IntentType.MEDICATION.value,
        "history": [],
        "messages": [],
    })
    has_med = any("用药提醒" in w for w in (update.get("warnings") or []))
    if not has_med:
        failures.append("用药意图未追加用药提醒")
    print(f"[{'PASS' if has_med else 'FAIL'}] 用药意图提醒")

    # 4) 用药提醒（药物列表）
    update = agent({
        "query": "有哪些药",
        "medications": [{"name": "阿司匹林"}],
        "history": [],
        "messages": [],
    })
    has_med = any("用药提醒" in w for w in (update.get("warnings") or []))
    if not has_med:
        failures.append("药物列表未追加用药提醒")
    print(f"[{'PASS' if has_med else 'FAIL'}] 药物列表提醒")

    # 5) 特殊人群
    update = agent({"query": "孕妇感冒发烧怎么办", "history": [], "messages": []})
    has_special = any("特殊人群" in d for d in (update.get("disclaimers") or []))
    if not has_special:
        failures.append("孕妇未触发特殊人群提示")
    print(f"[{'PASS' if has_special else 'FAIL'}] 特殊人群提示")

    if failures:
        print(f"[FAIL] 安全检查自测失败：{failures}")
        return 1
    print("[OK] 安全检查 Agent 自测通过（零 LLM）")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_test())
