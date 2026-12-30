"""通用对话 Agent（TDD §2.1 general_chat.py · 非医疗问题，直连 END）。

职责：友好回应非医疗问题，并在合适时机引导用户使用医疗问诊功能
（描述症状问科室 / 用药咨询 / 医学知识科普）。

输入：``AgentState.query`` / ``history``
输出：``final_answer`` / ``messages``

用法::

    python src/agents/general_chat.py   # 模块自测（需可用 LLM）
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

# 让 ``python src/agents/general_chat.py`` 从任意工作目录都能 import 项目包
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.llm_utils import format_history, invoke_text  # noqa: E402
from src.agents.state import AgentState  # noqa: E402
from src.common.logger import setup_logger  # noqa: E402

logger = setup_logger("agents.general_chat", "agents.log")

FALLBACK_ANSWER = (
    "您好！我是智慧医疗助手，很高兴为您服务。\n\n"
    "如果您有健康方面的疑问，可以这样告诉我：\n"
    "- 描述症状并询问该挂什么科，例如「最近头痛、头晕，应该挂什么科？」\n"
    "- 咨询用药建议，例如「高血压应该吃什么药？」\n"
    "- 了解医学知识，例如「糖尿病是什么病？」\n\n"
    "请问有什么可以帮您？"
)

SYSTEM_PROMPT = """你是一个友好、亲切的医疗问答助手。

要求：
1. 对非医疗问题（问候、闲聊、天气、生活常识等）给出自然、简短、友好的回应；
2. 如果用户的问题可能涉及健康，礼貌地引导用户使用本系统的医疗问诊功能：
   - 描述症状 → 推荐就诊科室
   - 询问用药 → 提供用药参考
   - 医学知识 → 医学科普
3. 不提供具体的疾病诊断或处方，不对医疗问题作答超出能力范围的内容；
4. 回答简洁，控制在 3~5 句话以内。"""


class GeneralChatAgent:
    """通用对话 Agent（friendly 助手 + 医疗功能引导）。"""

    def __call__(self, state: AgentState) -> Dict[str, Any]:
        query = str(state.get("query", "") or "").strip()
        if not query:
            return {
                "final_answer": FALLBACK_ANSWER,
                "messages": ["通用对话：空问题，返回引导话术"],
            }

        answer = ""
        used_fallback = False
        try:
            user_prompt = (
                f"历史对话：\n{format_history(state.get('history'))}\n\n"
                f"用户：{query}\n\n请给出友好回应。"
            )
            answer = invoke_text(SYSTEM_PROMPT, user_prompt, temperature=0.7)
        except Exception as exc:  # noqa: BLE001
            logger.warning("通用对话 LLM 调用失败，使用兜底话术：%s", exc)

        if not answer:
            answer = FALLBACK_ANSWER
            used_fallback = True

        return {
            "final_answer": answer,
            "messages": [
                "通用对话：完成" + ("（兜底话术）" if used_fallback else "")
            ],
        }


# ---------------------------------------------------------------------------
# 模块自测（需可用 LLM）
# ---------------------------------------------------------------------------
def _self_test() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    agent = GeneralChatAgent()
    update = agent({"query": "你好，今天天气怎么样？", "history": [], "messages": []})
    answer = update.get("final_answer") or ""
    print(f"通用对话回答：{answer[:200]}")
    if not answer:
        print("[FAIL] final_answer 为空")
        return 1
    print("[OK] 通用对话 Agent 自测通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_test())
