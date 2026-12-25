"""知识图谱导入脚本（抽取产物 → Neo4j）。

流程：
1. 读取 ``data/knowledge_graph/entities.json`` 与 ``relations.json``；
2. 连接 Neo4j（配置来自 ``.env`` → ``config.settings``）；
3. ``KnowledgeGraphBuilder``：
   - ``build_nodes()``：批量 MERGE 节点；
   - ``build_relations()``：批量 MERGE 关系；
   - ``build_all()``：先建节点，再建关系；
4. 分批：每 ``settings.graph_batch_size``（默认 500）条开启一个 session，
   批内逐条 MERGE 自动提交（``session.run(...).consume()``）；
5. 进度条（tqdm）+ 日志；
6. 导入完成后输出统计：节点总数（按类型）、关系总数（按类型）、图谱密度。

用法::

    python src/knowledge_graph/graph_builder.py build
    python -m src.knowledge_graph.graph_builder build
    python -m src.knowledge_graph.graph_builder clear    # 清空图数据（谨慎）
    python -m src.knowledge_graph.graph_builder stats    # 仅查看统计
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from neo4j import Driver, GraphDatabase
from neo4j.exceptions import Neo4jError
from tqdm import tqdm

# 让 ``python src/knowledge_graph/graph_builder.py`` 从任意工作目录都能 import 项目包
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.paths import DATA_KG_DIR  # noqa: E402
from config.settings import settings  # noqa: E402
from src.common.logger import setup_logger  # noqa: E402
from src.knowledge_graph.schema import (  # noqa: E402
    NODE_SCHEMAS,
    RELATION_SCHEMAS,
    NodeType,
    RelationType,
)
from src.knowledge_graph.schema_manager import SchemaManager  # noqa: E402

logger = setup_logger("knowledge_graph.graph_builder", "graph_builder.log")

ENTITIES_FILE = DATA_KG_DIR / "entities.json"
RELATIONS_FILE = DATA_KG_DIR / "relations.json"

_PRIMITIVE_TYPES = (str, int, float, bool)


# ===========================================================================
# 数据读取与契约校验（R1 / R5：类型必须来自 schema.py 枚举）
# ===========================================================================
def _atomic_enum_value(value: Any) -> Any:
    """枚举值转字符串，其他值原样返回。"""
    return value.value if hasattr(value, "value") else value


def _sanitize_properties(raw: Dict[str, Any], allowed: List[str], exclude: Optional[set] = None) -> Dict[str, Any]:
    """按 Schema 白名单过滤属性并清理 None / 空值 / 非 Neo4j 可存类型。"""
    exclude = exclude or set()
    result: Dict[str, Any] = {}
    for key, value in (raw or {}).items():
        if key in exclude or key not in allowed:
            continue
        value = _atomic_enum_value(value)
        if value is None or value == "" or value == []:
            continue
        if isinstance(value, _PRIMITIVE_TYPES):
            result[key] = value
        elif isinstance(value, list) and all(isinstance(x, _PRIMITIVE_TYPES) for x in value):
            result[key] = value
        else:
            logger.warning("跳过不可入库的属性 %s=%r（类型 %s）", key, value, type(value).__name__)
    return result


def load_entities(path: Path = ENTITIES_FILE) -> List[Dict[str, Any]]:
    """读取 entities.json 并校验类型 ⊆ NodeType。"""
    if not path.exists():
        raise FileNotFoundError(f"实体文件不存在：{path}（请先运行 scripts/run_extraction.py）")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"{path} 顶层应为实体列表")
    allowed_types = {n.value for n in NodeType}
    bad = [e for e in payload if not isinstance(e, dict) or e.get("type") not in allowed_types]
    if bad:
        sample = bad[0]
        detail = sample.get("type") if isinstance(sample, dict) else type(sample).__name__
        raise ValueError(
            f"entities.json 存在 {len(bad)} 条契约外/非法实体（示例 type={detail}）；"
            "修复：检查 scripts/run_extraction.py 并 clear + build 重建"
        )
    return payload


def load_relations(path: Path = RELATIONS_FILE) -> List[Dict[str, Any]]:
    """读取 relations.json 并校验类型 ⊆ RelationType。"""
    if not path.exists():
        raise FileNotFoundError(f"关系文件不存在：{path}（请先运行 scripts/run_extraction.py）")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"{path} 顶层应为关系列表")
    allowed_types = {r.value for r in RelationType}
    bad = [r for r in payload if not isinstance(r, dict) or r.get("type") not in allowed_types]
    if bad:
        sample = bad[0]
        detail = sample.get("type") if isinstance(sample, dict) else type(sample).__name__
        raise ValueError(
            f"relations.json 存在 {len(bad)} 条契约外/非法关系（示例 type={detail}）；"
            "修复：检查 scripts/run_extraction.py 并 clear + build 重建"
        )
    return payload


# ===========================================================================
# 知识图谱构建器
# ===========================================================================
class KnowledgeGraphBuilder:
    """Neo4j 知识图谱构建器（MERGE 幂等建图）。"""

    def __init__(
        self,
        driver: Optional[Driver] = None,
        uri: Optional[str] = None,
        auth: Optional[Tuple[str, str]] = None,
        batch_size: Optional[int] = None,
    ) -> None:
        if driver is not None:
            self.driver = driver
            self._owns_driver = False
        else:
            self.driver = GraphDatabase.driver(
                uri or settings.neo4j_uri,
                auth=auth or (settings.neo4j_user, settings.neo4j_password),
            )
            self._owns_driver = True
        self.batch_size = int(batch_size or settings.graph_batch_size)
        if self.batch_size <= 0:
            raise ValueError("batch_size 必须为正整数")

    def close(self) -> None:
        if self._owns_driver:
            try:
                self.driver.close()
            except Exception:  # noqa: BLE001
                pass

    def __enter__(self) -> "KnowledgeGraphBuilder":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Schema（约束/索引由 SchemaManager 统一管理，R1）
    # ------------------------------------------------------------------
    def create_indexes(self) -> Dict[str, Any]:
        """创建约束与索引：委托 ``SchemaManager``，不手写 Cypher。"""
        with SchemaManager(driver=self.driver) as manager:
            return manager.initialize_schema()

    # ------------------------------------------------------------------
    # 分批执行辅助
    # ------------------------------------------------------------------
    def _run_batches(
        self,
        items: List[Dict[str, Any]],
        desc: str,
        statement_handler,
    ) -> Tuple[int, int]:
        """按 batch_size 分批：每批一个 session，批内逐条 MERGE 自动提交。

        Returns:
            (成功执行条数, 跳过的无效条数)
        """
        total = len(items)
        if total == 0:
            logger.info("%s：无数据", desc)
            return 0, 0
        total_batches = (total + self.batch_size - 1) // self.batch_size
        succeeded = 0
        skipped = 0

        with tqdm(total=total, desc=desc, unit="条", dynamic_ncols=True) as pbar:
            for batch_idx, start in enumerate(range(0, total, self.batch_size), start=1):
                batch = items[start:start + self.batch_size]
                batch_ok = 0
                with self.driver.session() as session:
                    for item in batch:
                        try:
                            if statement_handler(session, item):
                                succeeded += 1
                                batch_ok += 1
                            else:
                                skipped += 1
                        except Neo4jError as exc:
                            skipped += 1
                            logger.error("%s 单条写入失败（%s）：%s", desc, item.get("name") or item.get("source"), exc)
                        pbar.update(1)
                logger.info(
                    "%s：批次 %d/%d 完成（本批 %d 条，成功 %d 条，跳过 %d 条，累计 %d/%d）",
                    desc, batch_idx, total_batches, len(batch), batch_ok,
                    len(batch) - batch_ok, start + len(batch), total,
                )
        return succeeded, skipped

    # ------------------------------------------------------------------
    # 节点构建
    # ------------------------------------------------------------------
    def _merge_node(self, session, entity: Dict[str, Any]) -> bool:
        etype = str(entity.get("type", "")).strip()
        try:
            node_type = NodeType(etype)
        except ValueError:
            logger.warning("跳过未知节点类型：%s", etype)
            return False

        cfg = NODE_SCHEMAS[node_type]
        key = cfg["key"]
        data = entity.get("data") if isinstance(entity.get("data"), dict) else {}
        name = str(entity.get("name", "")).strip()

        if key == "name":
            key_value = name or str(data.get("name", "")).strip()
        else:
            # 例如 Precaution 的主键属性是 content
            key_value = str(data.get(key) or name).strip()
        if not key_value:
            logger.warning("跳过缺少主键（%s）的 %s 实体：%r", key, node_type.value, entity)
            return False

        props = _sanitize_properties(data, cfg["properties"], exclude={key})
        label = node_type.value
        stmt = f"MERGE (n:{label} {{{key}: $key_value}}) SET n += $props"
        session.run(stmt, key_value=key_value, props=props).consume()
        return True

    def build_nodes(self, entities: Optional[List[Dict[str, Any]]] = None) -> Tuple[int, int]:
        """批量 MERGE 节点（每批一个 session，批内逐条自动提交）。"""
        if entities is None:
            entities = load_entities()
        logger.info("开始导入节点：共 %d 条，batch_size=%d", len(entities), self.batch_size)
        return self._run_batches(entities, "节点导入", self._merge_node)

    # ------------------------------------------------------------------
    # 关系构建
    # ------------------------------------------------------------------
    def _merge_relation(self, session, relation: Dict[str, Any]) -> bool:
        rtype = str(relation.get("type", "")).strip()
        try:
            rel_type = RelationType(rtype)
        except ValueError:
            logger.warning("跳过未知关系类型：%s", rtype)
            return False

        source = str(relation.get("source", "")).strip()
        target = str(relation.get("target", "")).strip()
        if not source or not target:
            logger.warning("跳过缺少起止节点的关系：%r", relation)
            return False

        rel_cfg = RELATION_SCHEMAS[rel_type]
        src_node: NodeType = rel_cfg["source"]
        tgt_node: NodeType = rel_cfg["target"]
        src_key = NODE_SCHEMAS[src_node]["key"]
        tgt_key = NODE_SCHEMAS[tgt_node]["key"]
        props = _sanitize_properties(
            relation.get("properties") or {}, rel_cfg.get("properties") or []
        )

        src_label = src_node.value
        tgt_label = tgt_node.value
        rel_label = rel_type.value
        stmt = (
            f"MATCH (a:{src_label} {{{src_key}: $source}}) "
            f"MATCH (b:{tgt_label} {{{tgt_key}: $target}}) "
            f"MERGE (a)-[r:{rel_label}]->(b) "
            f"SET r += $props"
        )
        session.run(stmt, source=source, target=target, props=props).consume()
        return True

    def build_relations(self, relations: Optional[List[Dict[str, Any]]] = None) -> Tuple[int, int]:
        """批量 MERGE 关系（每批一个 session，批内逐条自动提交）。"""
        if relations is None:
            relations = load_relations()
        logger.info("开始导入关系：共 %d 条，batch_size=%d", len(relations), self.batch_size)
        return self._run_batches(relations, "关系导入", self._merge_relation)

    # ------------------------------------------------------------------
    # 全量构建
    # ------------------------------------------------------------------
    def build_all(
        self,
        entities: Optional[List[Dict[str, Any]]] = None,
        relations: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """先建节点，再建关系。"""
        start = time.time()
        if entities is None:
            entities = load_entities()
        if relations is None:
            relations = load_relations()

        logger.info(
            "开始建图：实体 %d 条，关系 %d 条，batch_size=%d",
            len(entities), len(relations), self.batch_size,
        )
        # 建图前确保约束/索引已就绪（幂等）
        schema_result = self.create_indexes()
        if schema_result.get("failed"):
            logger.warning("Schema 初始化有 %d 条失败，继续建图", len(schema_result["failed"]))

        node_ok, node_skip = self.build_nodes(entities)
        rel_ok, rel_skip = self.build_relations(relations)
        elapsed = time.time() - start
        logger.info(
            "建图完成：节点成功 %d / 跳过 %d；关系成功 %d / 跳过 %d；耗时 %.1fs",
            node_ok, node_skip, rel_ok, rel_skip, elapsed,
        )
        return {
            "input_entities": len(entities),
            "input_relations": len(relations),
            "nodes_imported": node_ok,
            "nodes_skipped": node_skip,
            "relations_imported": rel_ok,
            "relations_skipped": rel_skip,
            "elapsed_seconds": round(elapsed, 2),
        }

    # ------------------------------------------------------------------
    # 清空（R5：clear + build 重建；谨慎使用）
    # ------------------------------------------------------------------
    def clear(self) -> Dict[str, Any]:
        """清空图数据库全部节点与关系（DETACH DELETE）。"""
        with self.driver.session() as session:
            before = session.run(
                "MATCH (n) RETURN count(n) AS nodes"
            ).single()
            rel_before = session.run(
                "MATCH ()-[r]->() RETURN count(r) AS rels"
            ).single()
            session.run("MATCH (n) DETACH DELETE n").consume()
        node_count = before["nodes"] if before else 0
        rel_count = rel_before["rels"] if rel_before else 0
        logger.warning("已清空图数据库：删除节点 %d 个、关系 %d 条", node_count, rel_count)
        return {"deleted_nodes": node_count, "deleted_relations": rel_count}

    # ------------------------------------------------------------------
    # 统计
    # ------------------------------------------------------------------
    def get_stats(self) -> Dict[str, Any]:
        """查询 Neo4j 当前图统计：节点按类型、关系按类型、图谱密度。"""
        with self.driver.session() as session:
            node_records = list(session.run(
                "MATCH (n) UNWIND labels(n) AS label "
                "RETURN label, count(*) AS count ORDER BY count DESC"
            ))
            rel_records = list(session.run(
                "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS count ORDER BY count DESC"
            ))

        nodes_by_type = {str(r["label"]): int(r["count"]) for r in node_records}
        relations_by_type = {str(r["type"]): int(r["count"]) for r in rel_records}
        total_nodes = sum(nodes_by_type.values())
        total_relations = sum(relations_by_type.values())
        # 有向简单图密度：E / (N * (N - 1))；N <= 1 时密度为 0
        density = (
            total_relations / (total_nodes * (total_nodes - 1))
            if total_nodes > 1 else 0.0
        )
        return {
            "total_nodes": total_nodes,
            "total_relations": total_relations,
            "nodes_by_type": nodes_by_type,
            "relations_by_type": relations_by_type,
            "density": density,
        }


# ===========================================================================
# 输出与 CLI
# ===========================================================================
def print_stats(stats: Dict[str, Any], build_result: Optional[Dict[str, Any]] = None) -> None:
    print("\n" + "=" * 64)
    print("知识图谱导入结果统计")
    print("=" * 64)
    if build_result is not None:
        print(f"输入实体：{build_result['input_entities']} 条；"
              f"导入成功 {build_result['nodes_imported']} 条，跳过 {build_result['nodes_skipped']} 条")
        print(f"输入关系：{build_result['input_relations']} 条；"
              f"导入成功 {build_result['relations_imported']} 条，跳过 {build_result['relations_skipped']} 条")
        print(f"建图耗时：{build_result['elapsed_seconds']} 秒")
        print("-" * 64)

    print(f"Neo4j 节点总数：{stats['total_nodes']}")
    for label, count in stats["nodes_by_type"].items():
        print(f"  - {label}: {count}")
    print(f"Neo4j 关系总数：{stats['total_relations']}")
    for rtype, count in stats["relations_by_type"].items():
        print(f"  - {rtype}: {count}")

    n = stats["total_nodes"]
    e = stats["total_relations"]
    density = stats["density"]
    print("-" * 64)
    print(f"图谱密度（有向简单图 E / (N*(N-1))）：{density:.8f}（{density * 100:.5f}%）")
    print(f"  其中 N={n}，E={e}")
    print(f"数据源：{ENTITIES_FILE}")
    print(f"        {RELATIONS_FILE}")
    print("=" * 64)


def main(argv: Optional[List[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(description="智慧问诊Agent系统 - 知识图谱导入")
    parser.add_argument(
        "action", nargs="?", default="build", choices=["build", "clear", "stats"],
        help="build=导入图谱（默认）；clear=清空图数据；stats=仅查看统计",
    )
    parser.add_argument(
        "--batch-size", type=int, default=settings.graph_batch_size,
        help=f"每批条数（默认 {settings.graph_batch_size}）",
    )
    args = parser.parse_args(argv)

    builder = KnowledgeGraphBuilder(batch_size=args.batch_size)
    try:
        builder.driver.verify_connectivity()
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] 无法连接 Neo4j（{settings.neo4j_uri}）：{exc}")
        print("修复建议：docker-compose up -d neo4j，并检查 .env 的 NEO4J_* 配置")
        builder.close()
        return 1

    try:
        build_result: Optional[Dict[str, Any]] = None
        if args.action == "clear":
            builder.clear()
        elif args.action == "build":
            entities = load_entities()
            relations = load_relations()
            build_result = builder.build_all(entities, relations)
        stats = builder.get_stats()
        print_stats(stats, build_result)

        if build_result is not None and (
            build_result["nodes_skipped"] > 0 or build_result["relations_skipped"] > 0
        ):
            logger.warning("建图过程存在跳过条目，请检查日志 logs/graph_builder.log")
        logger.info("操作完成：action=%s，统计=%s", args.action, json.dumps(stats, ensure_ascii=False))
        return 0
    finally:
        builder.close()


if __name__ == "__main__":
    raise SystemExit(main())
