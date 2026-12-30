"""知识图谱只读查询封装（Agent 与 @tool 共用，TDD §2.1 / §6.3）。

所有 Cypher 语句只读（``MATCH`` / ``RETURN``），节点 label 与关系类型一律从
``src/knowledge_graph/schema.py`` 的 ``NodeType`` / ``RelationType`` 枚举取值拼装
（R1：禁止手写类型名字符串）。

查询失败（Neo4j 不可达 / 语句异常）时记录警告并返回空列表，由调用方 Agent 执行
降级兜底，不阻断主链路。

用法::

    from src.knowledge_graph.graph_queries import GraphQueries, get_graph_queries

    gq = get_graph_queries()
    gq.get_departments_by_symptoms(["头痛", "头晕"])
    gq.get_medications_by_symptoms(["头痛"])
    gq.get_medication_interactions("阿司匹林")
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

# 让直接运行/导入该文件时都能找到项目包
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from neo4j import Driver, GraphDatabase  # noqa: E402

from config.settings import settings  # noqa: E402
from src.common.logger import setup_logger  # noqa: E402
from src.knowledge_graph.schema import NodeType, RelationType  # noqa: E402

logger = setup_logger("knowledge_graph.graph_queries", "graph_queries.log")

# 契约类型取值（R1：从枚举派生）
_DISEASE = NodeType.DISEASE.value
_SYMPTOM = NodeType.SYMPTOM.value
_MEDICATION = NodeType.MEDICATION.value
_DEPARTMENT = NodeType.DEPARTMENT.value

_HAS_SYMPTOM = RelationType.HAS_SYMPTOM.value
_BELONGS_TO_DEPARTMENT = RelationType.BELONGS_TO_DEPARTMENT.value
_TREATED_BY_MEDICATION = RelationType.TREATED_BY_MEDICATION.value
_INTERACTS_WITH = RelationType.INTERACTS_WITH.value


def _clean_names(names: Optional[Sequence[str]]) -> List[str]:
    """去空、去重并保持原顺序的实体名列表。"""
    result: List[str] = []
    for name in names or []:
        text = str(name).strip()
        if text and text not in result:
            result.append(text)
    return result


class GraphQueries:
    """知识图谱只读查询封装。

    Args:
        driver: 可选 Neo4j Driver（测试注入用）；不传则按 ``config.settings`` 懒创建。
    """

    def __init__(self, driver: Optional[Driver] = None) -> None:
        self._driver: Optional[Driver] = driver
        self._owns_driver = driver is None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # 连接管理
    # ------------------------------------------------------------------
    def get_driver(self) -> Driver:
        """懒创建 Neo4j Driver。"""
        with self._lock:
            if self._driver is None:
                self._driver = GraphDatabase.driver(
                    settings.neo4j_uri,
                    auth=(settings.neo4j_user, settings.neo4j_password),
                )
            return self._driver

    def close(self) -> None:
        """关闭连接（仅关闭自己创建的 Driver）。"""
        if self._owns_driver and self._driver is not None:
            try:
                self._driver.close()
            except Exception as exc:  # noqa: BLE001
                logger.warning("关闭 Neo4j Driver 失败：%s", exc)
            finally:
                self._driver = None

    def __enter__(self) -> "GraphQueries":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _run(self, query: str, **params: Any) -> List[Dict[str, Any]]:
        """执行只读 Cypher；失败返回空列表（降级不阻断主链路）。"""
        try:
            with self.get_driver().session() as session:
                return [dict(record) for record in session.run(query, **params)]
        except Exception as exc:  # noqa: BLE001
            logger.warning("Neo4j 查询失败，返回空结果：%s", exc)
            return []

    # ------------------------------------------------------------------
    # 疾病 / 科室 / 药物查询
    # ------------------------------------------------------------------
    def get_diseases_by_symptoms(
        self,
        symptoms: Sequence[str],
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """按症状查可能疾病（按匹配症状数降序）。

        Returns:
            ``[{"name", "description", "matched_symptoms", "symptom_count"}, ...]``
        """
        names = _clean_names(symptoms)
        if not names:
            return []
        query = f"""
        MATCH (d:{_DISEASE})-[:{_HAS_SYMPTOM}]->(s:{_SYMPTOM})
        WHERE s.name IN $symptoms
        RETURN d.name AS name,
               d.description AS description,
               collect(DISTINCT s.name) AS matched_symptoms,
               count(DISTINCT s.name) AS symptom_count
        ORDER BY symptom_count DESC, name ASC
        LIMIT $limit
        """
        return self._run(query, symptoms=names, limit=int(limit))

    def get_departments_by_symptoms(
        self,
        symptoms: Sequence[str],
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """按症状查推荐科室（疾病→症状→疾病→科室，按优先级排序）。

        优先级：关系属性 ``priority``（1=首选，2=次选）升序；其次命中疾病数 / 匹配度降序。

        Returns:
            ``[{"name", "description", "diseases", "matched_symptoms", "score", "priority"}, ...]``
        """
        names = _clean_names(symptoms)
        if not names:
            return []
        query = f"""
        MATCH (d:{_DISEASE})-[:{_HAS_SYMPTOM}]->(s:{_SYMPTOM})
        WHERE s.name IN $symptoms
        MATCH (d)-[b:{_BELONGS_TO_DEPARTMENT}]->(dep:{_DEPARTMENT})
        RETURN dep.name AS name,
               dep.description AS description,
               collect(DISTINCT d.name) AS diseases,
               collect(DISTINCT s.name) AS matched_symptoms,
               count(DISTINCT s.name) AS score,
               min(coalesce(b.priority, 2)) AS priority
        ORDER BY priority ASC, score DESC, name ASC
        LIMIT $limit
        """
        return self._run(query, symptoms=names, limit=int(limit))

    def get_medications_by_diseases(
        self,
        diseases: Sequence[str],
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """按疾病查治疗药物（疾病→药物，按一线用药 / 证据排序）。"""
        names = _clean_names(diseases)
        if not names:
            return []
        query = f"""
        MATCH (d:{_DISEASE})-[r:{_TREATED_BY_MEDICATION}]->(m:{_MEDICATION})
        WHERE d.name IN $diseases
        RETURN m.name AS name,
               m.category AS category,
               m.side_effects AS side_effects,
               m.contraindications AS contraindications,
               m.dosage AS dosage,
               collect(DISTINCT d.name) AS diseases,
               max(CASE WHEN r.is_first_line THEN 1 ELSE 0 END) AS is_first_line,
               collect(DISTINCT r.evidence_level) AS evidence_levels
        ORDER BY is_first_line DESC, name ASC
        LIMIT $limit
        """
        return self._run(query, diseases=names, limit=int(limit))

    def get_medications_by_symptoms(
        self,
        symptoms: Sequence[str],
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """按症状查可能用到的药物（症状→疾病→药物，按命中疾病匹配度排序）。"""
        names = _clean_names(symptoms)
        if not names:
            return []
        query = f"""
        MATCH (d:{_DISEASE})-[:{_HAS_SYMPTOM}]->(s:{_SYMPTOM})
        WHERE s.name IN $symptoms
        WITH d, count(DISTINCT s) AS matched
        MATCH (d)-[r:{_TREATED_BY_MEDICATION}]->(m:{_MEDICATION})
        RETURN m.name AS name,
               m.category AS category,
               m.side_effects AS side_effects,
               m.contraindications AS contraindications,
               m.dosage AS dosage,
               collect(DISTINCT d.name) AS diseases,
               sum(matched) AS score,
               max(CASE WHEN r.is_first_line THEN 1 ELSE 0 END) AS is_first_line,
               collect(DISTINCT r.evidence_level) AS evidence_levels
        ORDER BY is_first_line DESC, score DESC, name ASC
        LIMIT $limit
        """
        return self._run(query, symptoms=names, limit=int(limit))

    def get_medication_interactions(
        self,
        medication_name: str,
    ) -> List[Dict[str, Any]]:
        """查某药与其他药的相互作用（单药查询，不是批量 IN $drugs，TDD §6.3）。

        Returns:
            ``[{"drug", "severity", "description"}, ...]``
        """
        name = (medication_name or "").strip()
        if not name:
            return []
        query = f"""
        MATCH (m1:{_MEDICATION} {{name: $name}})-[r:{_INTERACTS_WITH}]->(m2:{_MEDICATION})
        RETURN m2.name AS drug,
               r.severity AS severity,
               r.description AS description
        """
        return self._run(query, name=name)

    def get_disease_info(self, name: str) -> Optional[Dict[str, Any]]:
        """查单个疾病的基础信息（描述 / 症状 / 科室 / 药物）。"""
        key = (name or "").strip()
        if not key:
            return None
        query = f"""
        MATCH (d:{_DISEASE} {{name: $name}})
        OPTIONAL MATCH (d)-[:{_HAS_SYMPTOM}]->(s:{_SYMPTOM})
        OPTIONAL MATCH (d)-[:{_BELONGS_TO_DEPARTMENT}]->(dep:{_DEPARTMENT})
        OPTIONAL MATCH (d)-[:{_TREATED_BY_MEDICATION}]->(m:{_MEDICATION})
        RETURN d.name AS name,
               d.description AS description,
               collect(DISTINCT s.name) AS symptoms,
               collect(DISTINCT dep.name) AS departments,
               collect(DISTINCT m.name) AS medications
        """
        rows = self._run(query, name=key)
        return rows[0] if rows else None

    def get_related_diseases(
        self,
        name: str,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """查与某疾病共享症状的相关疾病（按共享症状数降序）。"""
        key = (name or "").strip()
        if not key:
            return []
        query = f"""
        MATCH (d:{_DISEASE} {{name: $name}})-[:{_HAS_SYMPTOM}]->(s:{_SYMPTOM})
              <-[:{_HAS_SYMPTOM}]-(other:{_DISEASE})
        WHERE other.name <> d.name
        RETURN other.name AS name,
               count(DISTINCT s) AS shared_symptom_count,
               collect(DISTINCT s.name) AS shared_symptoms
        ORDER BY shared_symptom_count DESC, name ASC
        LIMIT $limit
        """
        return self._run(query, name=key, limit=int(limit))

    def get_medication_info(self, name: str) -> Optional[Dict[str, Any]]:
        """查单个药物的基础信息（类别 / 副作用 / 禁忌症 / 用法用量 / 相关疾病）。"""
        key = (name or "").strip()
        if not key:
            return None
        query = f"""
        MATCH (m:{_MEDICATION} {{name: $name}})
        OPTIONAL MATCH (m)<-[:{_TREATED_BY_MEDICATION}]-(d:{_DISEASE})
        RETURN m.name AS name,
               m.category AS category,
               m.side_effects AS side_effects,
               m.contraindications AS contraindications,
               m.dosage AS dosage,
               collect(DISTINCT d.name) AS diseases
        """
        rows = self._run(query, name=key)
        return rows[0] if rows else None

    def get_graph_stats(self) -> Dict[str, int]:
        """快速统计图谱规模（节点数 / 关系数）。"""
        rows = self._run(
            "MATCH (n) WITH count(n) AS nodes "
            "MATCH ()-[r]->() RETURN nodes, count(r) AS relations"
        )
        if not rows:
            return {"nodes": 0, "relations": 0}
        return {
            "nodes": int(rows[0].get("nodes") or 0),
            "relations": int(rows[0].get("relations") or 0),
        }


# ----------------------------------------------------------------------
# 进程级单例
# ----------------------------------------------------------------------
_shared_queries: Optional[GraphQueries] = None
_shared_lock = threading.Lock()


def get_graph_queries() -> GraphQueries:
    """获取进程级共享的 ``GraphQueries`` 单例。"""
    global _shared_queries
    if _shared_queries is None:
        with _shared_lock:
            if _shared_queries is None:
                _shared_queries = GraphQueries()
    return _shared_queries


__all__ = ["GraphQueries", "get_graph_queries"]
