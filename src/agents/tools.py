"""医学知识 ReAct Agent 可调用的工具集（TDD §2.1 tools.py）。

每个 ``@tool`` 的约束：
- 清晰 docstring（模型据此决定何时调用）；
- 一律返回 ``str``（ToolNode 需要可序列化文本）；
- 内部 try/except 兜底：查不到返回"未找到……"，DB/向量库异常返回"查询失败：……"，
  绝不抛异常（否则一次报错会打断 ReAct 循环）；
- 图谱可能缺失的属性一律用 ``.get(...)`` 容错。

工具清单：
- ``search_knowledge_graph(entity)``：知识图谱精确查询（疾病↔症状/科室/药物/相关疾病，
  查不到再按症状反查疾病）；
- ``semantic_search(query)``：FAISS 向量语义召回（top_k=5）；
- ``get_medication_info(name)``：药物详情（类别/副作用/禁忌/用法用量/相互作用）。

用法::

    from src.agents.tools import search_knowledge_graph, semantic_search, get_medication_info
    print(search_knowledge_graph.invoke({"entity": "高血压"}))

    python src/agents/tools.py   # 模块自测
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

# 让 ``python src/agents/tools.py`` 从任意工作目录都能 import 项目包
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.tools import tool  # noqa: E402

from src.common.logger import setup_logger  # noqa: E402

logger = setup_logger("agents.tools", "agents.log")

INTERACTION_FALLBACK = "本系统未内置完整药物相互作用库，联用风险请以药师/权威数据库为准。"


def _fmt_value(value: Any, default: str = "暂无记录") -> str:
    """把图谱字段安全格式化为字符串（.get 容错 + 空值兜底）。"""
    if value is None or value == "" or value == []:
        return default
    if isinstance(value, (list, tuple, set)):
        items = [str(v).strip() for v in value if str(v).strip()]
        return "、".join(items) if items else default
    return str(value).strip() or default


def _format_graph_queries() -> Any:
    """懒获取 GraphQueries 单例（避免模块导入即建连接）。"""
    from src.knowledge_graph.graph_queries import get_graph_queries

    return get_graph_queries()


@tool
def search_knowledge_graph(entity: str) -> str:
    """在医学知识图谱中精确查询一个实体的关联信息。

    适用场景：用户询问某个具体疾病（如"高血压"）的症状、就诊科室、常用药物、
    相关疾病，或询问某个症状（如"头痛"）可能对应的疾病。
    输入 entity 为疾病名或症状名（中文标准名称）。
    返回图谱中查到的描述、症状、科室、药物、相关疾病等文本信息。
    """
    name = str(entity or "").strip()
    if not name:
        return "未找到：实体名称为空，请提供疾病名或症状名。"
    try:
        gq = _format_graph_queries()

        # 1) 按疾病名精确查询：描述 / 症状 / 科室 / 药物 / 相关疾病
        info = gq.get_disease_info(name)
        if info:
            lines: List[str] = [f"【疾病】{info.get('name') or name}"]
            description = str(info.get("description") or "").strip()
            if description:
                lines.append(f"描述：{description[:500]}")
            lines.append(f"常见症状：{_fmt_value(info.get('symptoms'))}")
            lines.append(f"就诊科室：{_fmt_value(info.get('departments'))}")
            lines.append(f"常用药物：{_fmt_value(info.get('medications'))}")
            try:
                related = gq.get_related_diseases(name, limit=5)
            except Exception as exc:  # noqa: BLE001
                logger.warning("查询相关疾病失败（%s）：%s", name, exc)
                related = []
            if related:
                rel_lines = []
                for item in related:
                    other = str(item.get("name") or "").strip()
                    if not other:
                        continue
                    shared = _fmt_value(item.get("shared_symptoms"), "")
                    suffix = f"（共同症状：{shared}）" if shared else ""
                    rel_lines.append(f"- {other}{suffix}")
                if rel_lines:
                    lines.append("相关疾病：\n" + "\n".join(rel_lines))
            return "\n".join(lines)

        # 2) 不是疾病名：按症状反查可能疾病
        diseases = gq.get_diseases_by_symptoms([name], limit=8)
        if diseases:
            lines = [f"【症状】{name} 可能相关的疾病："]
            for item in diseases:
                disease = str(item.get("name") or "").strip()
                if not disease:
                    continue
                desc = str(item.get("description") or "").strip()
                matched = _fmt_value(item.get("matched_symptoms"), name)
                detail = f"（匹配症状：{matched}）"
                if desc:
                    detail += f"：{desc[:150]}"
                lines.append(f"- {disease}{detail}")
            return "\n".join(lines)

        # 3) 兜底：按药物名查询（用户直接问某个药时）
        med = gq.get_medication_info(name)
        if med:
            return _format_medication(med, [])

        return f"未找到与「{name}」相关的知识图谱信息。"
    except Exception as exc:  # noqa: BLE001
        logger.warning("search_knowledge_graph 查询失败（%s）：%s", name, exc)
        return f"查询失败：{exc}"


@tool
def semantic_search(query: str) -> str:
    """对医学知识库做向量语义检索，返回与问题语义最相近的实体（名称、类型、相似度）。

    适用场景：用户的问法比较口语化、无法精确对应标准疾病/症状名，或需要检索
    检查、饮食、注意事项、并发症等宽泛的医学知识时使用。
    输入 query 为用户的自然语言问题或关键词。
    """
    text = str(query or "").strip()
    if not text:
        return "未找到：查询内容为空。"
    try:
        # 懒导入：向量栈（sentence-transformers）缺失时也返回文本而不是抛异常
        # 进程级单例：避免每次 semantic_search 重复加载 BGE-M3 模型（评估/线上共用）
        from src.vector_store.search import get_shared_retriever

        retriever = get_shared_retriever()
        results = retriever.search(text, top_k=5)
    except Exception as exc:  # noqa: BLE001
        logger.warning("semantic_search 查询失败（%s）：%s", text, exc)
        return f"查询失败：{exc}"

    if not results:
        return f"未找到与「{text}」语义相关的实体。"

    lines: List[str] = [f"语义检索「{text}」命中以下实体："]
    for item in results:
        name = str(item.get("name") or "").strip()
        etype = str(item.get("type") or "未知类型")
        score = item.get("score")
        score_text = f"{float(score):.3f}" if isinstance(score, (int, float)) else "未知"
        lines.append(f"- {name}({etype}, 相似度 {score_text})")
    return "\n".join(lines)


def _format_medication(info: Dict[str, Any], interactions: List[Dict[str, Any]]) -> str:
    """把药物信息与相互作用格式化为文本（字段缺失容错）。"""
    name = str(info.get("name") or "").strip()
    lines: List[str] = [f"【药物】{name}"]
    lines.append(f"类别：{_fmt_value(info.get('category'))}")
    lines.append(f"副作用：{_fmt_value(info.get('side_effects'))}")
    lines.append(f"禁忌症：{_fmt_value(info.get('contraindications'))}")
    lines.append(f"用法用量：{_fmt_value(info.get('dosage'), '暂无记录，请遵医嘱或参考药品说明书')}")
    diseases = info.get("diseases") or []
    if diseases:
        lines.append(f"相关疾病：{_fmt_value(diseases)}")
    if interactions:
        lines.append("已知药物相互作用：")
        for item in interactions:
            drug = str(item.get("drug") or "").strip()
            severity = str(item.get("severity") or "未知").strip()
            desc = str(item.get("description") or "").strip()
            lines.append(f"- 与{drug}（严重程度：{severity}）：{desc or '暂无说明'}")
    else:
        lines.append(f"药物相互作用：{INTERACTION_FALLBACK}")
    lines.append("提示：请遵医嘱用药，具体用法用量以医生处方和药品说明书为准。")
    return "\n".join(lines)


@tool
def get_medication_info(name: str) -> str:
    """查询某种药物的详细信息，包括类别、副作用、禁忌症、用法用量、相关疾病与药物相互作用。

    适用场景：用户询问具体药物的副作用、禁忌人群、能否与其他药同服、用法用量等。
    输入 name 为药物名称（中文通用名，如"阿司匹林"）。
    """
    med_name = str(name or "").strip()
    if not med_name:
        return "未找到：药物名称为空。"
    try:
        gq = _format_graph_queries()
        info = gq.get_medication_info(med_name)
        if not info:
            return f"未找到药物「{med_name}」的信息。"
        try:
            interactions = gq.get_medication_interactions(med_name)
        except Exception as exc:  # noqa: BLE001
            logger.warning("查询药物相互作用失败（%s）：%s", med_name, exc)
            interactions = []
        return _format_medication(info, interactions)
    except Exception as exc:  # noqa: BLE001
        logger.warning("get_medication_info 查询失败（%s）：%s", med_name, exc)
        return f"查询失败：{exc}"


AGENT_TOOLS = [search_knowledge_graph, semantic_search, get_medication_info]
TOOL_NAMES = [t.name for t in AGENT_TOOLS]

__all__ = [
    "AGENT_TOOLS",
    "TOOL_NAMES",
    "get_medication_info",
    "search_knowledge_graph",
    "semantic_search",
]


# ---------------------------------------------------------------------------
# 模块自测（零 LLM；Neo4j / 向量库不可用时验证兜底文本）
# ---------------------------------------------------------------------------
def _self_test() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass

    print(f"工具清单：{TOOL_NAMES}")
    failures: List[str] = []

    for tool_obj in AGENT_TOOLS:
        if not getattr(tool_obj, "description", "").strip():
            failures.append(f"工具 {tool_obj.name} 缺少 docstring")

    probes = [
        (search_knowledge_graph, {"entity": "高血压"}, "search_knowledge_graph"),
        (search_knowledge_graph, {"entity": "不存在的实体xyz"}, "search_knowledge_graph(未找到)"),
        (get_medication_info, {"name": "阿司匹林"}, "get_medication_info"),
        (semantic_search, {"query": "高血压"}, "semantic_search"),
    ]
    for tool_obj, args, label in probes:
        try:
            result = tool_obj.invoke(args)
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{label} 抛出异常：{exc}")
            continue
        if not isinstance(result, str):
            failures.append(f"{label} 返回类型非 str：{type(result).__name__}")
        print(f"[{'PASS' if isinstance(result, str) else 'FAIL'}] {label} -> {result[:120].replace(chr(10), ' ')}")

    if failures:
        print(f"[FAIL] tools 自测失败：{failures}")
        return 1
    print("[OK] tools 自测通过（所有工具均返回 str 且不抛异常）")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_test())
