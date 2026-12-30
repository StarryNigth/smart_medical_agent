"""科室推荐 Agent（TDD §2.1 department_recommender.py · 图谱检索 + LLM 择优）。

流程：
1. 调用 ``GraphQueries.get_departments_by_symptoms`` 查「症状→疾病→科室」候选，
   图谱按优先级（关系 priority 升序、命中匹配度降序）排序；
2. LLM（导诊专家）仅作为参考对候选做择优/排序（禁止编造候选之外的科室）；
3. LLM 失败时回退图谱排序结果；
4. 图谱无候选时由 LLM 直接兜底推荐；仍无结果则提示补充信息。

输入：``AgentState.query`` / ``symptoms``
输出：``departments``（list[str]，按优先级排序）/ ``messages``

用法::

    python src/agents/department_recommender.py   # 模块自测（图谱 + LLM）
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# 让 ``python src/agents/department_recommender.py`` 从任意工作目录都能 import 项目包
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.llm_utils import invoke_text, parse_json_object  # noqa: E402
from src.agents.state import AgentState  # noqa: E402
from src.common.logger import setup_logger  # noqa: E402
from src.knowledge_graph.graph_queries import GraphQueries, get_graph_queries  # noqa: E402

logger = setup_logger("agents.department_recommender", "agents.log")

MAX_DEPARTMENTS = 3

SYSTEM_PROMPT = """你是一个医院导诊专家，负责根据患者症状推荐最合适的就诊科室。

你会收到从知识图谱检索到的候选科室（按匹配度排序）。请：
1. 只从候选科室中选择，禁止推荐候选列表之外的科室；
2. 结合症状与候选科室的疾病/说明，选出最合适的 1~3 个科室并按优先级从高到低排序；
3. 为每个科室给出简短的理由。

只输出一个 JSON 对象，不要输出任何额外文字或 Markdown：
{"departments": [{"name": "科室名", "reason": "推荐理由"}]}"""

DIRECT_FALLBACK_PROMPT = """你是一个医院导诊专家。知识图谱暂未命中候选科室，请根据患者的症状描述，
用常识推荐 1~3 个最合适的就诊科室（从高到低排序），并给出简短理由。
若症状信息不足，departments 返回空列表。

只输出一个 JSON 对象，不要输出任何额外文字或 Markdown：
{"departments": [{"name": "科室名", "reason": "推荐理由"}]}"""


class DepartmentRecommenderAgent:
    """科室推荐 Agent（图谱候选 + LLM 择优，图谱/LLM 双向回退）。"""

    def __init__(self, graph_queries: Optional[GraphQueries] = None) -> None:
        self._graph_queries = graph_queries

    def _get_graph_queries(self) -> GraphQueries:
        return self._graph_queries or get_graph_queries()

    @staticmethod
    def _parse_llm_departments(content: str) -> List[Dict[str, str]]:
        """解析 LLM 输出的科室列表（兼容 dict 与纯字符串元素）。"""
        parsed = parse_json_object(content)
        raw = parsed.get("departments") or []
        if not isinstance(raw, list):
            return []
        result: List[Dict[str, str]] = []
        for item in raw:
            if isinstance(item, dict):
                name = str(item.get("name", "")).strip()
                reason = str(item.get("reason", "")).strip()
            else:
                name = str(item).strip()
                reason = ""
            if name:
                result.append({"name": name, "reason": reason})
        return result

    def _llm_select(
        self,
        query: str,
        symptoms: List[str],
        candidates: List[Dict[str, Any]],
    ) -> List[Dict[str, str]]:
        """让 LLM 从图谱候选中择优排序；任何失败返回空列表由调用方回退。"""
        lines = []
        for idx, c in enumerate(candidates, start=1):
            diseases = "、".join(str(x) for x in (c.get("diseases") or [])[:5])
            desc = str(c.get("description") or "").strip()
            lines.append(
                f"{idx}. {c.get('name', '')}（优先级 {c.get('priority', 2)}，"
                f"匹配度 {c.get('score', 0)}，相关疾病：{diseases or '无'}；说明：{desc or '无'}）"
            )
        user_prompt = (
            f"患者描述：{query}\n"
            f"症状：{'、'.join(symptoms) if symptoms else '未提供'}\n"
            f"候选科室：\n" + "\n".join(lines) + "\n\n请从候选科室中择优并只输出 JSON。"
        )
        content = invoke_text(SYSTEM_PROMPT, user_prompt, temperature=0.2)
        picked = self._parse_llm_departments(content)

        # 只保留候选名单中的科室，防止 LLM 编造契约外科室
        allowed = [str(c.get("name", "")).strip() for c in candidates]
        allowed_set = {name for name in allowed if name}
        valid: List[Dict[str, str]] = []
        seen: set[str] = set()
        for item in picked:
            name = item["name"]
            if name in allowed_set and name not in seen:
                seen.add(name)
                valid.append(item)
        # 保持图谱排序作为兜底补充，避免 LLM 漏选
        for name in allowed:
            if name and name not in seen and len(valid) < MAX_DEPARTMENTS:
                seen.add(name)
                valid.append({"name": name, "reason": "图谱匹配"})
        return valid[:MAX_DEPARTMENTS]

    def __call__(self, state: AgentState) -> Dict[str, Any]:
        query = str(state.get("query", "") or "").strip()
        symptoms = [str(s).strip() for s in (state.get("symptoms") or []) if str(s).strip()]

        candidates: List[Dict[str, Any]] = []
        try:
            candidates = self._get_graph_queries().get_departments_by_symptoms(
                symptoms, limit=8
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("科室推荐图谱查询失败：%s", exc)

        picked: List[Dict[str, str]] = []
        source = ""
        if candidates:
            try:
                picked = self._llm_select(query, symptoms, candidates)
                source = "图谱候选+LLM择优"
            except Exception as exc:  # noqa: BLE001
                logger.warning("科室推荐 LLM 择优失败，回退图谱排序：%s", exc)
            if not picked:
                picked = [
                    {"name": str(c.get("name", "")).strip(), "reason": "图谱匹配"}
                    for c in candidates
                    if str(c.get("name", "")).strip()
                ][:MAX_DEPARTMENTS]
                source = "图谱排序回退"
        else:
            # Tier2：图谱无候选时由 LLM 常识兜底
            try:
                user_prompt = (
                    f"患者描述：{query}\n"
                    f"已提取症状：{'、'.join(symptoms) if symptoms else '未提取到'}\n"
                    "请推荐就诊科室并只输出 JSON。"
                )
                content = invoke_text(DIRECT_FALLBACK_PROMPT, user_prompt, temperature=0.2)
                picked = self._parse_llm_departments(content)[:MAX_DEPARTMENTS]
                source = "LLM常识兜底"
            except Exception as exc:  # noqa: BLE001
                logger.warning("科室推荐 LLM 兜底失败：%s", exc)

        departments: List[str] = []
        for item in picked:
            name = item["name"]
            if name and name not in departments:
                departments.append(name)

        if departments:
            reasons = "；".join(
                f"{item['name']}：{item['reason']}" for item in picked if item.get("reason")
            )
            message = f"科室推荐：{'、'.join(departments)}（来源：{source}）"
            if reasons:
                message += f"｜{reasons}"
        else:
            message = "科室推荐：暂无推荐结果，建议补充症状描述后重试"

        return {
            "departments": departments,
            "messages": [message],
        }


# ---------------------------------------------------------------------------
# 模块自测（图谱 + LLM）
# ---------------------------------------------------------------------------
def _self_test() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    agent = DepartmentRecommenderAgent()
    state: AgentState = {
        "query": "头痛、头晕挂什么科",
        "symptoms": ["头痛", "头晕"],
        "history": [],
        "messages": [],
    }
    update = agent(state)
    departments = update.get("departments") or []
    print(f"科室推荐结果：{departments}")
    print(f"轨迹：{update.get('messages')}")
    if not isinstance(departments, list):
        print("[FAIL] departments 应为 list")
        return 1
    print("[OK] 科室推荐 Agent 自测完成" if departments else "[WARN] 图谱/LLM 未返回科室（检查 Neo4j 与模型配置）")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_test())
