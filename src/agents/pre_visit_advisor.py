"""就医指导 Agent（TDD §2.1 pre_visit_advisor.py · LLM 结构化输出 + 规则兜底）。

输入：``AgentState.query`` / ``symptoms`` / ``departments`` / ``severity``
输出：``advice``（list[str]）/ ``messages``

LLM 调用失败或返回空列表时，回退到预设就医准备清单兜底。

用法::

    python src/agents/pre_visit_advisor.py   # 模块自测（LLM + 兜底）
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

# 让 ``python src/agents/pre_visit_advisor.py`` 从任意工作目录都能 import 项目包
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.llm_utils import invoke_text, parse_json_object  # noqa: E402
from src.agents.state import AgentState  # noqa: E402
from src.common.logger import setup_logger  # noqa: E402

logger = setup_logger("agents.pre_visit_advisor", "agents.log")

# LLM 失败时的预设兜底清单（TDD：规则兜底）
DEFAULT_PRE_VISIT_ADVICE: List[str] = [
    "就诊前整理好症状出现的时间、频率、诱因和变化过程，便于医生快速了解病情。",
    "携带既往病历、检查报告、影像资料及正在服用的药物清单。",
    "如需空腹抽血、腹部超声等检查，请提前确认要求并做好空腹准备。",
    "就诊时如实告知过敏史、慢性病史、用药史及是否处于孕期/哺乳期。",
    "在医生明确诊断前，不要自行服用药物或随意调整原有用药。",
    "若症状急性加重或出现危急表现，请立即前往急诊或拨打急救电话（120）。",
]

SYSTEM_PROMPT = """你是一个就医顾问，负责根据患者症状与推荐科室给出实用的就诊前准备和注意事项。

要求：
1. 给出 4~6 条具体、可执行的建议，涵盖：就诊前准备（携带资料、记录症状）、就诊当天注意事项、检查前准备（如空腹）、就诊时需告知医生的信息；
2. 语言简洁明了，每条一句话，不要编造具体医院或医生的信息；
3. 不要自行添加免责声明（系统会统一添加）。

只输出一个 JSON 对象，不要输出任何额外文字或 Markdown：
{"advice": ["建议1", "建议2", "..."]}"""


class PreVisitAdvisorAgent:
    """就医指导 Agent（LLM 生成就医建议，失败回退预设清单）。"""

    def __call__(self, state: AgentState) -> Dict[str, Any]:
        query = str(state.get("query", "") or "").strip()
        symptoms = [str(s).strip() for s in (state.get("symptoms") or []) if str(s).strip()]
        departments = [str(d).strip() for d in (state.get("departments") or []) if str(d).strip()]
        severity = str(state.get("severity", "") or "").strip()

        advice: List[str] = []
        used_fallback = False
        try:
            user_prompt = (
                f"患者描述：{query}\n"
                f"症状：{'、'.join(symptoms) if symptoms else '未提供'}\n"
                f"推荐科室：{'、'.join(departments) if departments else '待定'}\n"
                f"严重程度：{severity or '未知'}\n\n"
                "请给出就诊前准备与注意事项，只输出 JSON。"
            )
            content = invoke_text(SYSTEM_PROMPT, user_prompt, temperature=0.3)
            parsed = parse_json_object(content)
            raw = parsed.get("advice") or []
            if isinstance(raw, list):
                advice = [str(item).strip() for item in raw if str(item).strip()]
            elif isinstance(raw, str) and raw.strip():
                advice = [raw.strip()]
        except Exception as exc:  # noqa: BLE001
            logger.warning("就医指导 LLM 调用失败，回退预设清单：%s", exc)

        if not advice:
            advice = list(DEFAULT_PRE_VISIT_ADVICE)
            used_fallback = True

        message = f"就医指导：已生成 {len(advice)} 条建议"
        if used_fallback:
            message += "（预设清单兜底）"

        return {
            "advice": advice,
            "messages": [message],
        }


# ---------------------------------------------------------------------------
# 模块自测（LLM + 兜底）
# ---------------------------------------------------------------------------
def _self_test() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    agent = PreVisitAdvisorAgent()
    state: AgentState = {
        "query": "最近头痛，挂什么科",
        "symptoms": ["头痛"],
        "departments": ["神经内科"],
        "severity": "medium",
        "history": [],
        "messages": [],
    }
    update = agent(state)
    advice = update.get("advice") or []
    print(f"就医建议条数：{len(advice)}")
    for i, item in enumerate(advice, start=1):
        print(f"  {i}. {item}")
    if not advice:
        print("[FAIL] advice 为空")
        return 1
    print("[OK] 就医指导 Agent 自测通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_test())
