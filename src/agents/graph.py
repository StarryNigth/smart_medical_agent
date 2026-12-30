"""LangGraph 状态图编排（TDD §2.1 graph.py · 9 个 Agent 节点）。

路由拓扑（意图五分类 → 医疗分支 → 汇聚安全检查 → 答案融合）：

    START
      └─ intent_classifier
           ├─ appointment → symptom_detector → department_recommender → pre_visit_advisor ┐
           ├─ medication  → symptom_detector → medication_advisor ────────────────────────┤
           ├─ knowledge   → medical_knowledge ────────────────────────────────────────────┤
           ├─ emergency   → safety_checker（急症警告）────────────────────────────────────┤
           │                                                                              ▼
           │                                                                    safety_checker
           │                                                                              │
           │                                                                       answer_fusion → END
           └─ general → general_chat → END（刻意不经安全检查，TDD §2.1）

公开接口：
- ``build_graph()``：构建并编译状态图；
- ``get_graph()``：进程级编译结果缓存（避免重复编译）；
- ``route_by_intent(state)`` / ``route_after_symptom(state)``：条件路由函数；
- ``get_mermaid_diagram()``：输出 Mermaid 流程图文本；
- ``run(query, history=None, callbacks=None, thread_id=None)``：供 API 层调用的同步执行入口，
  返回最终 ``AgentState``；
- ``run_stream(query, history=None, callbacks=None, thread_id=None)``：流式执行入口，
  逐节点产出 updates 事件（供 SSE 层消费）；
- ``run_with_trace(query, history=None, callbacks=None, thread_id=None)``：额外返回节点执行链路
  （调试/自测用）。

执行态持久化（TDD §13）：API 层必须传入 ``build_thread_id(user.id, req.session_id)``；
不传 ``thread_id`` 时自动生成 ``anon:<uuid12>`` 并在轮尾删除（评测/自测零改动）。
每轮调用前 ``begin_turn()`` 清空执行态，避免累加字段跨轮翻倍。

用法::

    python src/agents/graph.py              # 模块自测（完整问答流程）
    python src/agents/graph.py --mermaid    # 仅输出 Mermaid 图
"""

from __future__ import annotations

import argparse
import sys
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

# 让 ``python src/agents/graph.py`` 从任意工作目录都能 import 项目包
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langgraph.graph import END, START, StateGraph  # noqa: E402

from src.agents.answer_fusion import AnswerFusionAgent  # noqa: E402
from src.agents.checkpointer import (  # noqa: E402
    ANON_THREAD_PREFIX,
    begin_turn,
    build_thread_id,
    end_turn,
    get_checkpointer,
    get_thread_state,
    make_run_config,
)
from src.agents.department_recommender import DepartmentRecommenderAgent  # noqa: E402
from src.agents.general_chat import GeneralChatAgent  # noqa: E402
from src.agents.intent_classifier import IntentClassifierAgent  # noqa: E402
from src.agents.medical_knowledge import MedicalKnowledgeAgent  # noqa: E402
from src.agents.medication_advisor import MedicationAdvisorAgent  # noqa: E402
from src.agents.pre_visit_advisor import PreVisitAdvisorAgent  # noqa: E402
from src.agents.safety_checker import SafetyCheckerAgent  # noqa: E402
from src.agents.state import (  # noqa: E402
    ACCUMULATING_FIELDS,
    AgentState,
    IntentType,
    create_initial_state,
)
from src.agents.symptom_detector import SymptomDetectorAgent  # noqa: E402
from src.common.logger import setup_logger  # noqa: E402

logger = setup_logger("agents.graph", "agents.log")

# 节点名称（与 TDD §2.1 文件名一一对应）
NODE_INTENT_CLASSIFIER = "intent_classifier"
NODE_SYMPTOM_DETECTOR = "symptom_detector"
NODE_DEPARTMENT_RECOMMENDER = "department_recommender"
NODE_MEDICATION_ADVISOR = "medication_advisor"
NODE_MEDICAL_KNOWLEDGE = "medical_knowledge"
NODE_PRE_VISIT_ADVISOR = "pre_visit_advisor"
NODE_SAFETY_CHECKER = "safety_checker"
NODE_ANSWER_FUSION = "answer_fusion"
NODE_GENERAL_CHAT = "general_chat"


# ===========================================================================
# 条件路由函数
# ===========================================================================
def route_by_intent(state: AgentState) -> str:
    """意图识别后路由：返回目标节点名。

    intent 缺失或不在 ``IntentType`` 值域内时兜底为 general。
    """
    intent = str(state.get("intent", "") or "").strip()
    mapping = {
        IntentType.APPOINTMENT.value: NODE_SYMPTOM_DETECTOR,
        IntentType.MEDICATION.value: NODE_SYMPTOM_DETECTOR,
        IntentType.KNOWLEDGE.value: NODE_MEDICAL_KNOWLEDGE,
        IntentType.EMERGENCY.value: NODE_SAFETY_CHECKER,
        IntentType.GENERAL.value: NODE_GENERAL_CHAT,
    }
    return mapping.get(intent, NODE_GENERAL_CHAT)


def route_after_symptom(state: AgentState) -> str:
    """症状检测后路由：appointment → 科室推荐，medication → 用药建议。"""
    intent = str(state.get("intent", "") or "").strip()
    if intent == IntentType.MEDICATION.value:
        return NODE_MEDICATION_ADVISOR
    return NODE_DEPARTMENT_RECOMMENDER


# ===========================================================================
# 状态图构建
# ===========================================================================
def build_graph():
    """构建并编译医疗问答状态图（每次调用创建新的编译实例）。"""
    workflow = StateGraph(AgentState)

    # ---- 9 个 Agent 节点 ----
    workflow.add_node(NODE_INTENT_CLASSIFIER, IntentClassifierAgent())
    workflow.add_node(NODE_SYMPTOM_DETECTOR, SymptomDetectorAgent())
    workflow.add_node(NODE_DEPARTMENT_RECOMMENDER, DepartmentRecommenderAgent())
    workflow.add_node(NODE_MEDICATION_ADVISOR, MedicationAdvisorAgent())
    workflow.add_node(NODE_MEDICAL_KNOWLEDGE, MedicalKnowledgeAgent())
    workflow.add_node(NODE_PRE_VISIT_ADVISOR, PreVisitAdvisorAgent())
    workflow.add_node(NODE_SAFETY_CHECKER, SafetyCheckerAgent())
    workflow.add_node(NODE_ANSWER_FUSION, AnswerFusionAgent())
    workflow.add_node(NODE_GENERAL_CHAT, GeneralChatAgent())

    # ---- 入口 ----
    workflow.add_edge(START, NODE_INTENT_CLASSIFIER)

    # ---- 意图分流 ----
    workflow.add_conditional_edges(
        NODE_INTENT_CLASSIFIER,
        route_by_intent,
        {
            NODE_SYMPTOM_DETECTOR: NODE_SYMPTOM_DETECTOR,
            NODE_MEDICAL_KNOWLEDGE: NODE_MEDICAL_KNOWLEDGE,
            NODE_SAFETY_CHECKER: NODE_SAFETY_CHECKER,
            NODE_GENERAL_CHAT: NODE_GENERAL_CHAT,
        },
    )

    # ---- appointment 分支：症状 → 科室 → 就医指导 → 安全检查 ----
    workflow.add_conditional_edges(
        NODE_SYMPTOM_DETECTOR,
        route_after_symptom,
        {
            NODE_DEPARTMENT_RECOMMENDER: NODE_DEPARTMENT_RECOMMENDER,
            NODE_MEDICATION_ADVISOR: NODE_MEDICATION_ADVISOR,
        },
    )
    workflow.add_edge(NODE_DEPARTMENT_RECOMMENDER, NODE_PRE_VISIT_ADVISOR)
    workflow.add_edge(NODE_PRE_VISIT_ADVISOR, NODE_SAFETY_CHECKER)

    # ---- medication 分支：用药建议 → 安全检查 ----
    workflow.add_edge(NODE_MEDICATION_ADVISOR, NODE_SAFETY_CHECKER)

    # ---- knowledge 分支：医学知识 → 安全检查 ----
    workflow.add_edge(NODE_MEDICAL_KNOWLEDGE, NODE_SAFETY_CHECKER)

    # ---- 所有医疗流程汇聚：安全检查 → 答案融合 → END ----
    workflow.add_edge(NODE_SAFETY_CHECKER, NODE_ANSWER_FUSION)
    workflow.add_edge(NODE_ANSWER_FUSION, END)

    # ---- general 分支：通用对话直连 END ----
    workflow.add_edge(NODE_GENERAL_CHAT, END)

    # 执行态持久化（TDD §13）：checkpoint_enabled=false 时 get_checkpointer() 返回 None，
    # compile(checkpointer=None) 回退无持久化老路径，拓扑完全一致。
    checkpointer = get_checkpointer()
    app = workflow.compile(checkpointer=checkpointer)
    logger.info(
        "医疗问答状态图编译完成（9 个节点，checkpointer=%s）",
        type(checkpointer).__name__ if checkpointer is not None else "None",
    )
    return app


_compiled_app = None
_compiled_lock = threading.Lock()


def get_graph():
    """获取进程级编译好的状态图（双检锁单例）。"""
    global _compiled_app
    if _compiled_app is None:
        with _compiled_lock:
            if _compiled_app is None:
                _compiled_app = build_graph()
    return _compiled_app


# ===========================================================================
# Mermaid 可视化
# ===========================================================================
def get_mermaid_diagram() -> str:
    """返回状态图的 Mermaid 文本（可粘贴到支持 Mermaid 的 Markdown 渲染器）。"""
    return get_graph().get_graph().draw_mermaid()


# ===========================================================================
# 执行入口
# ===========================================================================
def _resolve_thread_id(thread_id: Optional[str]) -> str:
    """thread_id 为空时生成 ``anon:<uuid12>`` 临时线程（轮尾由 end_turn 回收）。"""
    if thread_id:
        return str(thread_id)
    return f"{ANON_THREAD_PREFIX}{uuid.uuid4().hex[:12]}"


def run(
    query: str,
    history: Optional[List[Any]] = None,
    callbacks: Optional[List[Any]] = None,
    thread_id: Optional[str] = None,
) -> AgentState:
    """调用医疗问答状态图（API 层统一入口）。

    多轮上下文 ``history`` 由 API 层从历史存储注入（已含归属校验与 token 预算）；
    图本身无状态，每次调用都从干净的 ``create_initial_state`` 起跑，并在轮首
    ``begin_turn`` 清空该 thread 的上一轮执行态。

    Args:
        query: 本轮用户原始问题。
        history: 多轮对话历史（可选）。
        callbacks: 可选的 LangChain callbacks（tracing 用）。
        thread_id: API 层传入 ``build_thread_id(user.id, session_id)``；
            缺省时自动生成 ``anon:<uuid12>`` 并在结束时删除。

    Returns:
        完整 ``AgentState``；API 层从中取 ``final_answer`` / ``intent`` /
        ``symptoms`` / ``departments`` / ``medications`` / ``disclaimers`` /
        ``warnings`` / ``linked_entities`` 组装响应。
    """
    app = get_graph()
    resolved = _resolve_thread_id(thread_id)
    initial_state = create_initial_state(query, history=history)
    begin_turn(resolved)
    try:
        config = make_run_config(resolved, callbacks=callbacks)
        final_state = app.invoke(initial_state, config=config)
        return final_state
    finally:
        end_turn(resolved)


def run_stream(
    query: str,
    history: Optional[List[Any]] = None,
    callbacks: Optional[List[Any]] = None,
    thread_id: Optional[str] = None,
) -> Iterator[Dict[str, Any]]:
    """流式执行状态图：``stream_mode="updates"`` 逐节点产出 ``{node_name: update}``。

    thread_id 生命周期与 :func:`run` 一致：轮首 ``begin_turn`` 清空、轮尾
    ``end_turn`` 回收 ``anon:`` 临时线程。
    """
    app = get_graph()
    resolved = _resolve_thread_id(thread_id)
    initial_state = create_initial_state(query, history=history)
    begin_turn(resolved)
    config = make_run_config(resolved, callbacks=callbacks)
    try:
        for chunk in app.stream(initial_state, config=config, stream_mode="updates"):
            yield chunk
    finally:
        end_turn(resolved)


def run_with_trace(
    query: str,
    history: Optional[List[Any]] = None,
    callbacks: Optional[List[Any]] = None,
    thread_id: Optional[str] = None,
) -> Tuple[AgentState, List[str]]:
    """执行状态图并返回 (最终状态, 实际经过的节点名链路)。

    通过 ``stream_mode="updates"`` 收集每个节点产出的状态更新，并按
    ``operator.add`` 累加语义自行合并，便于调试与自测输出完整执行链路。
    thread_id 生命周期与 :func:`run` 一致（缺省自动生成 ``anon:`` 并轮尾删除）。
    """
    app = get_graph()
    resolved = _resolve_thread_id(thread_id)
    state: Dict[str, Any] = dict(create_initial_state(query, history=history))
    trace: List[str] = []
    begin_turn(resolved)
    config = make_run_config(resolved, callbacks=callbacks)
    try:
        for chunk in app.stream(state, config=config, stream_mode="updates"):
            if not isinstance(chunk, dict):
                continue
            for node_name, update in chunk.items():
                if not isinstance(update, dict):
                    continue
                trace.append(str(node_name))
                for key, value in update.items():
                    if key in ACCUMULATING_FIELDS and isinstance(value, list):
                        state[key] = list(state.get(key) or []) + list(value)
                    else:
                        state[key] = value
        return state, trace  # type: ignore[return-value]
    finally:
        end_turn(resolved)


# ===========================================================================
# 模块自测：完整问答流程
# ===========================================================================
def _self_test(query: str = "我最近头痛、头晕，应该挂什么科？") -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass

    print("=" * 70)
    print("LangGraph 医疗问答完整流程测试")
    print("=" * 70)
    print(f"输入问题：{query}\n")

    final_state, trace = run_with_trace(query)

    print("Agent 执行链路：")
    print("  START -> " + " -> ".join(trace) + " -> END")
    print("\n执行轨迹（messages）：")
    for msg in final_state.get("messages") or []:
        print(f"  - {msg}")

    print("\n关键输出字段：")
    print(f"  intent      : {final_state.get('intent')}")
    print(f"  symptoms    : {final_state.get('symptoms')}")
    print(f"  severity    : {final_state.get('severity')}")
    print(f"  departments : {final_state.get('departments')}")
    print(f"  disclaimers : {final_state.get('disclaimers')}")
    print(f"  warnings    : {final_state.get('warnings')}")
    print(f"\n最终回答：\n{final_state.get('final_answer', '')}")

    errors: List[str] = []
    if final_state.get("intent") != IntentType.APPOINTMENT.value:
        errors.append(f"intent 应为 appointment，实际 {final_state.get('intent')!r}")
    if not final_state.get("symptoms"):
        errors.append("symptoms 为空")
    if not final_state.get("departments"):
        errors.append("departments 为空")
    if not final_state.get("final_answer"):
        errors.append("final_answer 为空")
    if not final_state.get("disclaimers"):
        errors.append("disclaimers 为空（安全检查未生效）")
    if NODE_SAFETY_CHECKER not in trace or NODE_ANSWER_FUSION not in trace:
        errors.append(f"链路未经过安全检查和答案融合：{trace}")

    # ---- checkpoint 断言（TDD §13.7，4 项）----
    print("\n执行态持久化（checkpoint）断言：")
    app = get_graph()
    saver = get_checkpointer()
    if app.checkpointer is None or saver is None:
        errors.append("checkpoint 断言 1 失败：app.checkpointer 为 None（未挂载持久化）")
        print("  [FAIL] 1. app.checkpointer is not None")
    else:
        print("  [OK] 1. app.checkpointer is not None")

        def _list_thread_ids() -> set:
            ids = set()
            for tup in saver.list(None):
                try:
                    ids.add(str(tup.config["configurable"]["thread_id"]))
                except (KeyError, TypeError):
                    continue
            return ids

        # 2. 匿名线程（本次完整流程）轮尾已回收
        leftover = sorted(t for t in _list_thread_ids() if t.startswith(ANON_THREAD_PREFIX))
        if leftover:
            errors.append(f"checkpoint 断言 2 失败：anon 临时线程未回收：{leftover}")
            print(f"  [FAIL] 2. anon 临时线程已回收：残留 {leftover}")
        else:
            print("  [OK] 2. anon 临时线程已回收")

        # 3. 显式 thread_id 落盘可回读；4. 同一 thread 二次执行不翻倍（begin_turn 生效）
        selftest_tid = build_thread_id("selftest", "graph-checkpoint")
        try:
            state1, _trace1 = run_with_trace(query, thread_id=selftest_tid)
            persisted = get_thread_state(selftest_tid)
            if (
                persisted
                and persisted.get("intent") == state1.get("intent")
                and persisted.get("final_answer")
                and persisted.get("symptoms") == state1.get("symptoms")
            ):
                print(f"  [OK] 3. 显式 thread_id 落盘可回读（{selftest_tid}）")
            else:
                errors.append(
                    f"checkpoint 断言 3 失败：回读状态与运行结果不一致（persisted={persisted!r}）"
                )
                print("  [FAIL] 3. 显式 thread_id 落盘可回读")

            state2, _trace2 = run_with_trace(query, thread_id=selftest_tid)
            duplicated = [
                f
                for f in ACCUMULATING_FIELDS
                if isinstance(state2.get(f), list)
                and len(state2.get(f) or []) != len(state1.get(f) or [])
            ]
            if (
                not duplicated
                and len(state2.get("symptoms") or []) == len(set(state2.get("symptoms") or []))
            ):
                print("  [OK] 4. 同一 thread 二次执行累加字段未翻倍")
            else:
                errors.append(
                    f"checkpoint 断言 4 失败：二次执行累加字段长度变化 {duplicated}；"
                    f"symptoms={state2.get('symptoms')!r}"
                )
                print("  [FAIL] 4. 同一 thread 二次执行累加字段未翻倍")
        finally:
            # 自测线程属 user_ 前缀，end_turn 不回收；显式清掉避免污染默认库
            begin_turn(selftest_tid)

    print("\n" + "=" * 70)
    if errors:
        print("[FAIL] 完整流程自测失败：")
        for err in errors:
            print(f"  - {err}")
        print("=" * 70)
        return 1
    print(f"[OK] 完整流程自测通过（经过 {len(trace)} 个节点：{' -> '.join(trace)}）")
    print("=" * 70)
    return 0


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    parser = argparse.ArgumentParser(description="智慧问诊 LangGraph 状态图")
    parser.add_argument("--mermaid", action="store_true", help="仅输出 Mermaid 流程图")
    parser.add_argument("--query", default="我最近头痛、头晕，应该挂什么科？", help="自测问题")
    args = parser.parse_args()
    if args.mermaid:
        print(get_mermaid_diagram())
        return 0
    return _self_test(args.query)


if __name__ == "__main__":
    raise SystemExit(main())
