"""LangGraph 全局状态契约（R1 单一事实来源 · 意图枚举唯一主人）。

本模块是 Agent 系统的**状态与意图契约**唯一主人：
- ``IntentType``：意图识别五分类（appointment / medication / knowledge / emergency / general）；
- ``AgentState``：LangGraph ``StateGraph`` 的全局状态（TypedDict）；
- ``create_initial_state``：每轮调用的初始状态构造器（history 由 API 层注入）。

规范（TDD 第 0 章）：
- R1：意图类型只允许在此定义；严重程度值域从 ``src/knowledge_graph/schema.py``
  的 ``SeverityLevel`` 导入，禁止手写 "low"/"medium"/"high" 字符串字面量。
- R2：状态字段供下游 Agent / API 层消费，字段名以本文件为准。
- 累加字段使用 ``Annotated[list[...], operator.add]``，使并发分支（如科室推荐与
  用药建议）的列表更新按追加合并，而不是互相覆盖。历史上同一 thread 重复 invoke
  会把旧值追加到新值上，轮次生命周期由 ``checkpointer.begin_turn`` 清空执行态解决。

用法::

    python src/agents/state.py   # 模块自检，失败退出码非 0
"""

from __future__ import annotations

import operator
import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, TypedDict, get_type_hints

# 让 ``python src/agents/state.py`` 从任意工作目录都能 import 项目包
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.knowledge_graph.schema import SeverityLevel  # noqa: E402


# ===========================================================================
# 意图类型（R1：唯一主人 = state.py 的 IntentType，禁止在别处手写字符串）
# ===========================================================================
class IntentType(StrEnum):
    """意图识别五分类（TDD §1.1：appointment / medication / knowledge / emergency / general）。"""

    APPOINTMENT = "appointment"   # 看病挂号：描述症状，想知道该挂什么科
    MEDICATION = "medication"     # 用药/治疗建议：询问治疗方法或用药
    KNOWLEDGE = "knowledge"       # 医学知识：咨询医学概念或知识
    EMERGENCY = "emergency"       # 急症：需要立即就医的危重症状
    GENERAL = "general"           # 通用对话：非医疗相关问题


# ===========================================================================
# 累加字段（Annotated[list, operator.add]）
# 共 10 个，与 TDD §13.3 登记一致；增删须同步更新该节
# ===========================================================================
ACCUMULATING_FIELDS: tuple[str, ...] = (
    "symptoms",
    "departments",
    "medications",
    "advice",
    "disclaimers",
    "warnings",
    "retrieved_entities",
    "retrieved_contexts",
    "linked_entities",
    "messages",
)


class AgentState(TypedDict, total=False):
    """LangGraph 全局状态（所有字段由 ``create_initial_state`` 初始化）。

    标量字段为“后写覆盖”（节点返回新值即替换）；列表字段为
    ``Annotated[list, operator.add]`` 累加更新，避免并行分支互相覆盖。
    """

    # ---- 输入 ----
    query: str              # 本轮用户原始问题
    history: list[dict[str, Any]]  # 多轮对话历史（API 层注入，含归属校验与 token 预算）

    # ---- 意图识别 ----
    intent: str             # IntentType.value

    # ---- 症状检测 ----
    symptoms: Annotated[list[str], operator.add]  # 症状列表
    severity: str           # SeverityLevel.value（low / medium / high）
    is_emergency: bool      # 是否急症
    needs_clarification: bool  # 信息不足需追问

    # ---- 科室推荐 ----
    departments: Annotated[list[str], operator.add]  # 推荐科室

    # ---- 用药建议 ----
    medications: Annotated[list[dict[str, Any]], operator.add]  # 药物信息

    # ---- 医学知识 ----
    knowledge_answer: str   # 医学知识回答
    retrieved_entities: Annotated[list[dict[str, Any]], operator.add]  # 检索到的知识图谱实体
    retrieved_contexts: Annotated[list[dict[str, Any]], operator.add]  # 向量/图谱混合检索上下文
    linked_entities: Annotated[list[dict[str, Any]], operator.add]     # 实体链接结果（R3 linked_entities）

    # ---- 就医指导 ----
    advice: Annotated[list[str], operator.add]  # 就医建议

    # ---- 安全检查 ----
    disclaimers: Annotated[list[str], operator.add]  # 免责声明（强制）
    warnings: Annotated[list[str], operator.add]     # 急症警告

    # ---- 答案融合 ----
    final_answer: str       # 最终回答

    # ---- 调试轨迹 ----
    messages: Annotated[list[str], operator.add]  # 节点执行轨迹（意图识别/症状检测…）


def create_initial_state(
    query: str,
    history: list[dict[str, Any]] | None = None,
) -> AgentState:
    """构造单轮调用的初始状态。

    ``history`` 由 API 层按 session 从历史存储加载后注入（已含归属校验与 token 预算）；
    图本身无状态，每次调用都是干净的初始状态。
    """
    return {
        "query": query,
        "history": list(history) if history else [],
        "intent": "",
        "symptoms": [],
        "severity": SeverityLevel.LOW.value,
        "is_emergency": False,
        "needs_clarification": False,
        "departments": [],
        "medications": [],
        "knowledge_answer": "",
        "retrieved_entities": [],
        "retrieved_contexts": [],
        "linked_entities": [],
        "advice": [],
        "disclaimers": [],
        "warnings": [],
        "final_answer": "",
        "messages": [],
    }


# ===========================================================================
# 模块自检（python src/agents/state.py）
# ===========================================================================
def _self_check() -> int:
    errors: list[str] = []
    # include_extras=True 保留 Annotated[...] 元数据；get_type_hints 解析延迟注解字符串
    hints = get_type_hints(AgentState, include_extras=True)

    # 1) 意图枚举：5 类且值为小写蛇形
    intents = [i.value for i in IntentType]
    if len(intents) != 5 or len(set(intents)) != 5:
        errors.append(f"IntentType 应为 5 类且不重复，实际 {intents}")
    expected_intents = {"appointment", "medication", "knowledge", "emergency", "general"}
    if set(intents) != expected_intents:
        errors.append(f"IntentType 值域不符：{intents}，应为 {sorted(expected_intents)}")

    # 2) 必选字段齐全（用户契约字段 + TDD 登记的扩展字段）
    required_fields = {
        "query", "intent", "symptoms", "severity", "departments", "medications",
        "knowledge_answer", "advice", "disclaimers", "warnings", "final_answer",
        "retrieved_entities", "history",
        "is_emergency", "needs_clarification", "retrieved_contexts",
        "linked_entities", "messages",
    }
    missing = sorted(required_fields - set(hints))
    if missing:
        errors.append(f"AgentState 缺少字段：{missing}")

    # 3) 累加字段：10 个，且 metadata 必须是 operator.add
    actual_accum = set(ACCUMULATING_FIELDS)
    if len(ACCUMULATING_FIELDS) != 10 or len(actual_accum) != 10:
        errors.append(f"累加字段应为 10 个且不重复，实际 {ACCUMULATING_FIELDS}")
    for name in ACCUMULATING_FIELDS:
        hint = hints.get(name)
        if hint is None:
            errors.append(f"累加字段 {name} 未在 AgentState 定义")
            continue
        meta = getattr(hint, "__metadata__", ())
        if operator.add not in meta:
            errors.append(f"字段 {name} 未使用 Annotated[..., operator.add]")
        if getattr(hint.__origin__, "__origin__", None) is not list:
            errors.append(f"字段 {name} 的底层类型应为 list")

    # 非累加字段不应带 operator.add
    for name, hint in hints.items():
        if name not in actual_accum and operator.add in getattr(hint, "__metadata__", ()):
            errors.append(f"字段 {name} 未登记在 ACCUMULATING_FIELDS 却使用了 operator.add")

    # 4) severity 值域来自 schema.SeverityLevel（R1）
    if "low" not in {s.value for s in SeverityLevel}:
        errors.append("SeverityLevel 值域缺少 low")

    # 5) 初始状态：所有字段有初值，history 可注入
    state = create_initial_state("我最近总是头疼", history=[{"role": "user", "content": "你好"}])
    if set(state) != set(hints):
        errors.append(f"create_initial_state 字段集与 AgentState 不一致："
                      f"{sorted(set(state) ^ set(hints))}")
    if state["query"] != "我最近总是头疼" or len(state["history"]) != 1:
        errors.append("create_initial_state 未正确注入 query / history")
    if state["intent"] != "" or state["symptoms"] != [] or state["disclaimers"] != []:
        errors.append("create_initial_state 未清空意图与列表字段")
    default_state = create_initial_state("q")
    if default_state["history"] != []:
        errors.append("create_initial_state 在 history=None 时应初始化为空列表")

    if errors:
        print("[FAIL] state.py 自检失败：")
        for err in errors:
            print(f"  - {err}")
        return 1
    print(
        f"[OK] state.py 自检通过：{len(hints)} 个状态字段、{len(ACCUMULATING_FIELDS)} 个累加字段、"
        f"{len(intents)} 类意图"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_check())
