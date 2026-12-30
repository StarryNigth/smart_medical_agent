"""向量检索模块（FAISS 语义召回 + Neo4j 图谱混合检索）。

对应 TDD §2.1 ``src/vector_store/search.py`` 与 §0 R4 索引与嵌入契约：

- ``VectorRetriever``：
  - 懒加载 FAISS 索引（``data/indexes/faiss.index``）与实体映射（``data/indexes/entities.json``）；
  - BGE-M3 嵌入模型**懒加载**且只允许本地目录（禁联网回退）；
  - ``search()``：纯向量语义召回，返回实体名称 / 类型 / 相似分数，过滤相似度低于
    ``settings.vector_similarity_threshold``（默认 0.80）的结果；
  - ``link_entities()``：实体链接（识别查询中直接提及的图谱实体）；
  - ``hybrid_search()``：向量召回 + Neo4j 图谱检索，合并结果并按 (name, type) 去重；
  - ``retrieve()``：混合检索完整结果（实体 + 图谱事实三元组），供 Agent 使用；
  - ``_distance_to_similarity()``：R4 相似度换算（内积→原值；L2→``1 - d/2``）。
- ``get_shared_retriever()``：进程级单例。
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# 让直接运行/导入该文件时都能找到项目包
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import faiss  # noqa: E402
import numpy as np  # noqa: E402
from neo4j import Driver, GraphDatabase  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from config.paths import DATA_INDEXES_DIR  # noqa: E402
from config.settings import settings  # noqa: E402
from src.common.logger import setup_logger  # noqa: E402
from src.knowledge_graph.schema import NodeType, RelationType  # noqa: E402

logger = setup_logger("vector_store.search", "vector_store.log")

# 契约内节点 label 与关系类型（R1：从枚举派生，禁止手写类型名字符串）
CONTRACT_LABELS: List[str] = [n.value for n in NodeType]
CONTRACT_RELATIONS: List[str] = [r.value for r in RelationType]


class VectorRetriever:
    """FAISS 向量召回 + Neo4j 图谱检索的混合检索器。

    Args:
        index_dir: 索引目录（默认 ``data/indexes``），内含 ``faiss.index`` 与 ``entities.json``。
        similarity_threshold: 向量相似度阈值（低于该值被过滤），默认取配置项。
        top_k: 向量检索默认候选数量，默认取配置项。
        enable_graph: 是否启用 Neo4j 图谱检索（关闭则退化为纯向量检索）。
        driver: 可选的 Neo4j Driver（测试注入用；不传则按配置懒创建）。
    """

    def __init__(
        self,
        index_dir: Optional[Path | str] = None,
        similarity_threshold: Optional[float] = None,
        top_k: Optional[int] = None,
        enable_graph: bool = True,
        driver: Optional[Driver] = None,
    ) -> None:
        self.index_dir = Path(index_dir) if index_dir is not None else DATA_INDEXES_DIR
        self.index_file = self.index_dir / "faiss.index"
        self.entities_file = self.index_dir / "entities.json"

        self.similarity_threshold = (
            settings.vector_similarity_threshold
            if similarity_threshold is None
            else float(similarity_threshold)
        )
        self.top_k = settings.vector_search_top_k if top_k is None else int(top_k)
        self.enable_graph = enable_graph

        self._index: Optional[faiss.Index] = None
        self._entities: List[Dict[str, Any]] = []
        self._entity_lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._model: Optional[SentenceTransformer] = None

        self._driver: Optional[Driver] = driver
        self._owns_driver = driver is None
        self._graph_available: Optional[bool] = None

    # ------------------------------------------------------------------
    # 资源加载（懒加载）
    # ------------------------------------------------------------------
    def _load_index(self) -> None:
        """加载 FAISS 索引与实体映射（幂等）。"""
        if self._index is not None:
            return
        if not self.index_file.exists():
            raise FileNotFoundError(
                f"FAISS 索引不存在：{self.index_file}；请先运行 python scripts/build_index.py"
            )
        if not self.entities_file.exists():
            raise FileNotFoundError(
                f"实体映射不存在：{self.entities_file}；请先运行 python scripts/build_index.py"
            )

        index = faiss.read_index(str(self.index_file))
        entities = json.loads(self.entities_file.read_text(encoding="utf-8"))
        if not isinstance(entities, list):
            raise ValueError(f"{self.entities_file} 顶层应为列表")
        if len(entities) != index.ntotal:
            raise ValueError(
                f"实体映射数量 {len(entities)} 与索引向量数量 {index.ntotal} 不一致（R4 契约）"
            )

        self._index = index
        self._entities = entities
        self._entity_lookup = {
            (str(e.get("name", "")), str(e.get("type", ""))): e.get("data") or {}
            for e in entities
            if isinstance(e, dict)
        }
        logger.info(
            "已加载 FAISS 索引：%s（d=%d，ntotal=%d）",
            self.index_file, index.d, index.ntotal,
        )

    def _get_embedding_model(self) -> SentenceTransformer:
        """懒加载本地 BGE-M3 嵌入模型（禁联网回退）。"""
        if self._model is None:
            model_path = Path(settings.embedding_model_path)
            if not model_path.is_absolute():
                model_path = PROJECT_ROOT / model_path
            if not model_path.is_dir():
                raise FileNotFoundError(f"BGE-M3 模型目录不存在：{model_path}")
            logger.info("懒加载 BGE-M3 模型：%s（仅本地目录）", model_path)
            self._model = SentenceTransformer(str(model_path), local_files_only=True)
        return self._model

    def _get_driver(self) -> Driver:
        """懒创建 Neo4j Driver。"""
        if self._driver is None:
            self._driver = GraphDatabase.driver(
                settings.neo4j_uri,
                auth=(settings.neo4j_user, settings.neo4j_password),
            )
            self._owns_driver = True
        return self._driver

    def _ensure_graph(self) -> bool:
        """检查 Neo4j 是否可用（结果缓存；不可用时混合检索自动降级为纯向量）。"""
        if not self.enable_graph:
            return False
        if self._graph_available is not None:
            return self._graph_available
        try:
            self._get_driver().verify_connectivity()
            self._graph_available = True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Neo4j 图谱检索不可用，降级为纯向量检索：%s", exc)
            self._graph_available = False
        return self._graph_available

    def load(self) -> Dict[str, Any]:
        """显式加载全部资源（索引、实体映射、嵌入模型、Neo4j 连通性），返回加载状态。"""
        self._load_index()
        self._get_embedding_model()
        graph_ok = self._ensure_graph()
        assert self._index is not None
        return {
            "index_file": str(self.index_file),
            "entities_file": str(self.entities_file),
            "index_type": type(self._index).__name__,
            "dimension": int(self._index.d),
            "ntotal": int(self._index.ntotal),
            "entities": len(self._entities),
            "similarity_threshold": self.similarity_threshold,
            "top_k": self.top_k,
            "graph_connected": graph_ok,
        }

    def close(self) -> None:
        """释放 Neo4j Driver 等资源。"""
        if self._driver is not None and self._owns_driver:
            try:
                self._driver.close()
            except Exception:  # noqa: BLE001
                pass
        self._driver = None
        self._graph_available = None

    def __enter__(self) -> "VectorRetriever":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------------
    # R4 相似度换算
    # ------------------------------------------------------------------
    def _distance_to_similarity(
        self,
        distance: float,
        metric_type: Optional[int] = None,
    ) -> float:
        """FAISS 距离 → 相似度（R4 契约：内积→原值；L2→``1 - d/2``）。

        Args:
            distance: FAISS 返回的距离/内积值。
            metric_type: 可选覆盖度量类型（默认取当前索引的度量类型）。
        """
        if metric_type is None:
            metric_type = (
                self._index.metric_type
                if self._index is not None
                else faiss.METRIC_INNER_PRODUCT
            )
        if metric_type == faiss.METRIC_L2:
            return float(1.0 - distance / 2.0)
        return float(distance)

    # ------------------------------------------------------------------
    # 查询向量编码
    # ------------------------------------------------------------------
    def _encode_query(self, query: str) -> np.ndarray:
        """将查询文本编码为归一化向量（与索引构建保持同一口径）。"""
        model = self._get_embedding_model()
        vector = model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.ascontiguousarray(vector, dtype=np.float32)

    # ------------------------------------------------------------------
    # 1. 向量检索（FAISS）
    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """向量语义检索：返回相似度不低于阈值的实体（名称 / 类型 / 相似分数）。

        Args:
            query: 查询文本。
            top_k: 候选数量（默认取实例配置）。
            similarity_threshold: 相似度阈值（默认取实例配置，默认 0.80）。

        Returns:
            按相似度降序排列的实体列表，元素结构::

                {"name": str, "type": str, "score": float, "sources": ["vector"], "data": dict}
        """
        query = (query or "").strip()
        if not query:
            return []

        self._load_index()
        assert self._index is not None

        k = self.top_k if top_k is None else int(top_k)
        threshold = (
            self.similarity_threshold
            if similarity_threshold is None
            else float(similarity_threshold)
        )
        if k <= 0:
            return []

        query_vector = self._encode_query(query)
        distances, indices = self._index.search(query_vector, min(k, self._index.ntotal))

        results: List[Dict[str, Any]] = []
        seen: set[Tuple[str, str]] = set()
        for distance, idx in zip(distances[0], indices[0]):
            idx = int(idx)
            if idx < 0 or idx >= len(self._entities):
                continue
            score = self._distance_to_similarity(float(distance))
            if score < threshold:  # 过滤相似度低于阈值的结果
                continue
            entity = self._entities[idx]
            name = str(entity.get("name", ""))
            entity_type = str(entity.get("type", ""))
            key = (name, entity_type)
            if key in seen:
                continue
            seen.add(key)
            results.append({
                "name": name,
                "type": entity_type,
                "score": round(score, 4),
                "sources": ["vector"],
                "data": entity.get("data") or {},
            })

        results.sort(key=lambda item: item["score"], reverse=True)
        logger.info(
            "向量检索 query=%r top_k=%d threshold=%.2f 命中 %d 条",
            query, k, threshold, len(results),
        )
        return results

    # ------------------------------------------------------------------
    # 2. 实体链接（查询中直接提及的图谱实体）
    # ------------------------------------------------------------------
    def link_entities(
        self,
        query: str,
        max_entities: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        """实体链接：识别查询文本中直接提及的索引实体（长名优先，去重）。

        Returns:
            ``[{"name": str, "type": str, "source": "mention"}, ...]``
        """
        query = (query or "").strip()
        if not query:
            return []
        self._load_index()

        limit = (
            settings.vector_max_linked_entities
            if max_entities is None
            else int(max_entities)
        )
        candidates: List[Tuple[int, str, str]] = []
        for entity in self._entities:
            name = str(entity.get("name", "")).strip()
            entity_type = str(entity.get("type", ""))
            # 至少 2 个字符，避免单字/空名噪声；查询中需完整出现该实体名
            if len(name) < 2 or name not in query:
                continue
            candidates.append((len(name), name, entity_type))

        # 长名优先，其次按名称排序保证确定性
        candidates.sort(key=lambda item: (-item[0], item[1]))
        linked: List[Dict[str, str]] = []
        seen: set[Tuple[str, str]] = set()
        for _, name, entity_type in candidates:
            key = (name, entity_type)
            if key in seen:
                continue
            seen.add(key)
            linked.append({"name": name, "type": entity_type, "source": "mention"})
            if len(linked) >= limit:
                break
        return linked

    # ------------------------------------------------------------------
    # 3. Neo4j 图谱检索
    # ------------------------------------------------------------------
    @staticmethod
    def _pick_node_type(labels: Sequence[str]) -> Optional[str]:
        """从节点 labels 中取出契约内的节点类型（非契约 label 返回 None）。"""
        for label in labels:
            if label in CONTRACT_LABELS:
                return label
        return None

    def _graph_search(
        self,
        seed_names: List[str],
        max_facts: Optional[int] = None,
        seed_keys: Optional[set[Tuple[str, str]]] = None,
    ) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
        """Neo4j 图谱检索：取种子实体的一跳关系事实。

        Args:
            seed_names: 种子实体名称（图谱按名称匹配，同名不同类型均命中）。
            max_facts: 返回事实上限。
            seed_keys: 已作为种子记录的 (name, type) 集合；这些端点不再重复列为邻居实体。

        Returns:
            (facts, neighbor_entities)
            - facts: ``[{"source", "source_type", "relation", "target", "target_type"}, ...]``
            - neighbor_entities: 事实中出现的非种子端点 ``[{"name", "type"}, ...]``
        """
        if not seed_names or not self._ensure_graph():
            return [], []

        limit = (
            settings.vector_graph_max_facts
            if max_facts is None
            else int(max_facts)
        )
        seed_set = set(seed_names)
        known_keys = seed_keys or set()

        query = """
        MATCH (a)-[r]->(b)
        WHERE (a.name IN $seed_names OR b.name IN $seed_names)
          AND any(l IN labels(a) WHERE l IN $labels)
          AND any(l IN labels(b) WHERE l IN $labels)
          AND type(r) IN $rel_types
        RETURN a.name AS source_name,
               labels(a) AS source_labels,
               type(r) AS relation,
               b.name AS target_name,
               labels(b) AS target_labels
        """
        try:
            with self._get_driver().session() as session:
                rows = [
                    dict(record)
                    for record in session.run(
                        query,
                        seed_names=seed_names,
                        labels=CONTRACT_LABELS,
                        rel_types=CONTRACT_RELATIONS,
                    )
                ]
        except Exception as exc:  # noqa: BLE001
            logger.warning("Neo4j 图谱检索失败，退化为纯向量结果：%s", exc)
            return [], []

        facts: List[Dict[str, str]] = []
        seen_facts: set[Tuple[str, str, str]] = set()
        neighbors: List[Dict[str, str]] = []
        seen_neighbors: set[Tuple[str, str]] = set()
        disease_type = NodeType.DISEASE.value

        for row in rows:
            source_name = str(row["source_name"])
            target_name = str(row["target_name"])
            source_type = self._pick_node_type(row["source_labels"] or [])
            target_type = self._pick_node_type(row["target_labels"] or [])
            if not source_type or not target_type:
                continue
            key = (source_name, str(row["relation"]), target_name)
            if key in seen_facts:
                continue
            seen_facts.add(key)
            facts.append({
                "source": source_name,
                "source_type": source_type,
                "relation": str(row["relation"]),
                "target": target_name,
                "target_type": target_type,
            })

        # 排序：疾病为核心的事实优先（疾病→… 最贴近问诊意图），其余按名称确定性排序
        def _rank(fact: Dict[str, str]) -> Tuple[int, str, str, str]:
            source, target = fact["source"], fact["target"]
            if source in seed_set and fact["source_type"] == disease_type:
                priority = 0
            elif source in seed_set or target in seed_set:
                priority = 1
            else:
                priority = 2
            return (priority, source, fact["relation"], target)

        facts.sort(key=_rank)
        facts = facts[:limit]

        for fact in facts:
            for name, entity_type in (
                (fact["source"], fact["source_type"]),
                (fact["target"], fact["target_type"]),
            ):
                if (name, entity_type) in known_keys:
                    continue
                key = (name, entity_type)
                if key in seen_neighbors:
                    continue
                seen_neighbors.add(key)
                neighbors.append({"name": name, "type": entity_type})

        return facts, neighbors

    # ------------------------------------------------------------------
    # 4. 混合检索（向量 + 图谱，合并去重）
    # ------------------------------------------------------------------
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """混合检索完整结果：向量召回 + 实体链接 + Neo4j 图谱检索，合并去重。

        Returns:
            {
              "query": str,
              "entities": [{"name", "type", "score", "sources", "data"}, ...],
              "facts": [...],          # Neo4j 图谱事实三元组
              "linked_entities": [...],# 实体链接结果
              "vector_count": int,
              "graph_fact_count": int,
            }
        """
        query = (query or "").strip()
        if not query:
            return {
                "query": query,
                "entities": [],
                "facts": [],
                "linked_entities": [],
                "vector_count": 0,
                "graph_fact_count": 0,
            }

        # 1) 向量语义召回（已按阈值 0.80 过滤）
        vector_results = self.search(query, top_k=top_k)

        # 2) 实体链接（查询中直接提及的图谱实体）
        linked = self.link_entities(query)

        # 3) 图谱检索：以 向量命中实体 + 链接实体 为种子
        seed_names: List[str] = []
        seed_keys: set[Tuple[str, str]] = set()
        for item in linked + vector_results:
            name = item["name"]
            if name and name not in seed_names:
                seed_names.append(name)
            if name:
                seed_keys.add((name, item["type"]))
        facts, neighbors = self._graph_search(seed_names, seed_keys=seed_keys)

        # 4) 合并去重：按 (name, type)；向量分数保留，图谱来源追加到 sources
        merged: Dict[Tuple[str, str], Dict[str, Any]] = {}
        order: List[Tuple[str, str]] = []

        def _ensure(item: Dict[str, Any], source: str) -> None:
            key = (item["name"], item["type"])
            if key not in merged:
                merged[key] = {
                    "name": item["name"],
                    "type": item["type"],
                    "score": item.get("score"),
                    "sources": [source],
                    "data": item.get("data")
                    or self._entity_lookup.get(key, {}),
                }
                order.append(key)
            else:
                entry = merged[key]
                if source not in entry["sources"]:
                    entry["sources"].append(source)
                # 同时命中向量与图谱时保留向量分数；仅图谱来源时 score 为 None
                if item.get("score") is not None and entry["score"] is None:
                    entry["score"] = item["score"]

        for item in vector_results:
            _ensure(item, "vector")
        for item in linked:
            _ensure({**item, "score": None}, "graph")
        for item in neighbors:
            _ensure({**item, "score": None}, "graph")

        entities = [merged[key] for key in order]
        logger.info(
            "混合检索 query=%r 向量命中=%d 链接实体=%d 图谱事实=%d 合并去重后实体=%d",
            query, len(vector_results), len(linked), len(facts), len(entities),
        )
        return {
            "query": query,
            "entities": entities,
            "facts": facts,
            "linked_entities": linked,
            "vector_count": len(vector_results),
            "graph_fact_count": len(facts),
        }

    def hybrid_search(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """混合检索实体列表（向量 + Neo4j 图谱，合并去重后的实体）。

        每条实体结构 ``{"name", "type", "score", "sources", "data"}``：
        - 向量命中：``score`` 为相似度（≥ 阈值 0.80），``sources`` 含 ``"vector"``；
        - 仅图谱命中：``score`` 为 ``None``，``sources`` 含 ``"graph"``。
        """
        return self.retrieve(query, top_k=top_k)["entities"]


# ----------------------------------------------------------------------
# 进程级单例
# ----------------------------------------------------------------------
_shared_retriever: Optional[VectorRetriever] = None
_shared_lock = threading.Lock()


def get_shared_retriever() -> VectorRetriever:
    """获取进程级共享的 ``VectorRetriever`` 单例（首次调用时创建）。"""
    global _shared_retriever
    if _shared_retriever is None:
        with _shared_lock:
            if _shared_retriever is None:
                _shared_retriever = VectorRetriever()
    return _shared_retriever


__all__ = ["VectorRetriever", "get_shared_retriever"]
