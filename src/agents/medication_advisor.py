"""用药建议 Agent（TDD §2.1 medication_advisor.py · 图谱检索 + LLM 择优）。

流程：
1. 调用 ``GraphQueries.get_medications_by_symptoms`` 查「症状→疾病→药物」候选；
2. LLM（药学顾问）从候选中筛选并排序（禁止编造候选之外的具体药物）；
3. 每条药物强制补齐「用法用量 / 副作用 / 禁忌症」三项（知识库缺失时诚实标注
   "请遵医嘱 / 详见说明书"，不编造），并强制附加「遵医嘱用药」提示；
4. 调用 ``get_medication_interactions`` 查已知相互作用；图谱无记录时诚实声明
   「本系统未内置完整药物相互作用库，联用风险请以药师/权威数据库为准」（TDD §6.3）。

输入：``AgentState.query`` / ``symptoms``
输出：``medications``（list[dict]）/ ``messages``

用法::

    python src/agents/medication_advisor.py   # 模块自测（图谱 + LLM）
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# 让 ``python src/agents/medication_advisor.py`` 从任意工作目录都能 import 项目包
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.llm_utils import invoke_text, parse_json_object  # noqa: E402
from src.agents.state import AgentState  # noqa: E402
from src.common.logger import setup_logger  # noqa: E402
from src.knowledge_graph.graph_queries import GraphQueries, get_graph_queries  # noqa: E402

logger = setup_logger("agents.medication_advisor", "agents.log")

MAX_MEDICATIONS = 5
DOCTOR_ADVICE = "请遵医嘱用药：具体用法、用量与疗程以医生处方和药品说明书为准，用药前请咨询医生或药师，切勿自行用药。"
INTERACTION_FALLBACK = "本系统未内置完整药物相互作用库，联用风险请以药师/权威数据库为准。"
MISSING_USAGE = "知识库暂未收录具体用法用量，请遵医嘱或参考药品说明书"
MISSING_SIDE_EFFECTS = "知识库暂未收录，请咨询医生或药师"
MISSING_CONTRAINDICATIONS = "知识库暂未收录，请咨询医生或药师"

SYSTEM_PROMPT = """你是一个药学顾问，负责根据患者症状和知识图谱候选药物给出用药参考。

你会收到候选药物列表（来自知识图谱的疾病-药物关系）。请：
1. 只从候选药物中选择最相关的 1~5 种，按相关度从高到低排序，禁止推荐候选之外的具体药物；
2. 不得编造候选数据之外的用法用量、副作用或禁忌症；
3. 输出每条药物的推荐理由。

只输出一个 JSON 对象，不要输出任何额外文字或 Markdown：
{"medications": [{"name": "药物名", "reason": "推荐理由"}]}"""


def _to_text(value: Any, default: str) -> Any:
    """把图谱字段转为可展示值；空值返回默认提示。"""
    if value is None or value == "" or value == []:
        return default
    if isinstance(value, list):
        items = [str(v).strip() for v in value if str(v).strip()]
        return items if items else default
    return str(value).strip()


class MedicationAdvisorAgent:
    """用药建议 Agent（图谱候选为主、LLM 择优排序，严格不编造药物信息）。"""

    def __init__(self, graph_queries: Optional[GraphQueries] = None) -> None:
        self._graph_queries = graph_queries

    def _get_graph_queries(self) -> GraphQueries:
        return self._graph_queries or get_graph_queries()

    @staticmethod
    def _llm_select(
        query: str,
        symptoms: List[str],
        candidates: List[Dict[str, Any]],
    ) -> List[Dict[str, str]]:
        """让 LLM 从候选中筛选排序；返回 [{"name", "reason"}]。"""
        lines = []
        for idx, c in enumerate(candidates, start=1):
            diseases = "、".join(str(x) for x in (c.get("diseases") or [])[:5])
            lines.append(
                f"{idx}. {c.get('name', '')}（分类：{c.get('category') or '未分类'}；"
                f"相关疾病：{diseases or '无'}）"
            )
        user_prompt = (
            f"患者描述：{query}\n"
            f"症状：{'、'.join(symptoms) if symptoms else '未提供'}\n"
            f"候选药物：\n" + "\n".join(lines) + "\n\n请筛选并排序候选药物，只输出 JSON。"
        )
        content = invoke_text(SYSTEM_PROMPT, user_prompt, temperature=0.2)
        parsed = parse_json_object(content)
        raw = parsed.get("medications") or []
        result: List[Dict[str, str]] = []
        allowed = {
            str(c.get("name", "")).strip()
            for c in candidates
            if str(c.get("name", "")).strip()
        }
        seen: set[str] = set()
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict):
                    name = str(item.get("name", "")).strip()
                    reason = str(item.get("reason", "")).strip()
                else:
                    name, reason = str(item).strip(), ""
                if name in allowed and name not in seen:
                    seen.add(name)
                    result.append({"name": name, "reason": reason})
        # 补充候选顺序（LLM 漏选时由图谱顺序补齐）
        for c in candidates:
            name = str(c.get("name", "")).strip()
            if name and name not in seen and len(result) < MAX_MEDICATIONS:
                seen.add(name)
                result.append({"name": name, "reason": "图谱匹配"})
        return result[:MAX_MEDICATIONS]

    def __call__(self, state: AgentState) -> Dict[str, Any]:
        query = str(state.get("query", "") or "").strip()
        symptoms = [str(s).strip() for s in (state.get("symptoms") or []) if str(s).strip()]

        candidates: List[Dict[str, Any]] = []
        try:
            candidates = self._get_graph_queries().get_medications_by_symptoms(
                symptoms, limit=12
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("用药建议图谱查询失败：%s", exc)

        if not candidates:
            return {
                "medications": [],
                "messages": [
                    "用药建议：知识图谱暂未检索到对症药物，无法给出具体药物推荐；"
                    "请咨询医生或药师，切勿自行用药。"
                ],
            }

        by_name = {str(c.get("name", "")).strip(): c for c in candidates}
        try:
            picked = self._llm_select(query, symptoms, candidates)
            source = "图谱候选+LLM择优"
        except Exception as exc:  # noqa: BLE001
            logger.warning("用药建议 LLM 择优失败，回退图谱排序：%s", exc)
            picked = [
                {"name": str(c.get("name", "")).strip(), "reason": "图谱匹配"}
                for c in candidates
                if str(c.get("name", "")).strip()
            ][:MAX_MEDICATIONS]
            source = "图谱排序回退"

        graph = self._get_graph_queries()
        medications: List[Dict[str, Any]] = []
        has_interaction_note = False
        for item in picked:
            name = item["name"]
            c = by_name.get(name, {})
            interactions: List[Dict[str, Any]] = []
            try:
                interactions = graph.get_medication_interactions(name)
            except Exception as exc:  # noqa: BLE001
                logger.warning("药物相互作用查询失败（%s）：%s", name, exc)
            if interactions:
                has_interaction_note = True
            medications.append({
                "name": name,
                "category": _to_text(c.get("category"), "未分类"),
                "usage": _to_text(c.get("dosage"), MISSING_USAGE),
                "side_effects": _to_text(c.get("side_effects"), MISSING_SIDE_EFFECTS),
                "contraindications": _to_text(
                    c.get("contraindications"), MISSING_CONTRAINDICATIONS
                ),
                "related_diseases": [
                    str(x) for x in (c.get("diseases") or []) if str(x).strip()
                ],
                "interactions": interactions,
                "reason": item.get("reason", ""),
                "notice": DOCTOR_ADVICE,
                "source": "knowledge_graph",
            })

        names = [m["name"] for m in medications]
        message = (
            f"用药建议：{'、'.join(names)}（来源：{source}）。{DOCTOR_ADVICE}"
        )
        if not has_interaction_note:
            message += INTERACTION_FALLBACK

        return {
            "medications": medications,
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
    agent = MedicationAdvisorAgent()
    state: AgentState = {
        "query": "高血压吃什么药？",
        "symptoms": ["高血压"],
        "history": [],
        "messages": [],
    }
    update = agent(state)
    medications = update.get("medications") or []
    print(f"用药建议结果：{[(m.get('name'), m.get('usage'), m.get('side_effects')) for m in medications]}")
    print(f"轨迹：{update.get('messages')}")
    required_keys = {"name", "usage", "side_effects", "contraindications", "notice"}
    for med in medications:
        missing = required_keys - set(med)
        if missing:
            print(f"[FAIL] 药物 {med.get('name')} 缺少字段：{sorted(missing)}")
            return 1
        if "遵医嘱" not in str(med.get("notice", "")):
            print(f"[FAIL] 药物 {med.get('name')} 缺少遵医嘱提示")
            return 1
    print("[OK] 用药建议 Agent 自测完成" if medications else "[WARN] 图谱/LLM 未返回药物（检查 Neo4j 与模型配置）")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_test())
