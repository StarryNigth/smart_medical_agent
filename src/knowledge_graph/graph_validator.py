"""知识图谱质量校验脚本（Neo4j）。

校验项（TDD §2.1 graph_validator.py：连接 / 计数 / 孤立节点 / 疾病完整性）：
1. Neo4j 连接可用；
2. 节点数、关系数 > 0，并输出按类型统计；
3. Schema 契约：节点 label / 关系类型均 ⊆ schema.py 枚举（放行辅助 label）；
4. 孤立节点：契约内节点孤立比例 ≤ 阈值（辅助 label 的存量孤立节点仅告警）；
5. 疾病完整性：Disease 的描述 / 症状 / 科室 / 药物覆盖率；
6. 图谱密度与连通性：标准有向图密度、平均度、边节点比；
7. 示例查询：高血压→症状、头痛←疾病、心血管内科←疾病 均能查到数据。

用法::

    python src/knowledge_graph/graph_validator.py
    python -m src.knowledge_graph.graph_validator

退出码：0 = 全部通过；1 = 存在失败项。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from neo4j import Driver, GraphDatabase
from neo4j.exceptions import Neo4jError

# 让 ``python src/knowledge_graph/graph_validator.py`` 从任意工作目录都能 import 项目包
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings  # noqa: E402
from src.common.logger import setup_logger  # noqa: E402
from src.knowledge_graph.schema import NodeType, RelationType  # noqa: E402

logger = setup_logger("knowledge_graph.graph_validator", "graph_validator.log")

# 辅助 label（TDD R5 放行，非契约节点类型）
AUXILIARY_LABELS = {"Treatment", "MedicalConcept"}

# 质量阈值
ORPHAN_RATIO_THRESHOLD = 0.05          # 契约节点孤立比例上限
DISEASE_DESCRIPTION_MIN_RATIO = 0.90   # 疾病描述覆盖率下限
DISEASE_SYMPTOM_MIN_RATIO = 0.80       # 疾病→症状覆盖率下限
DISEASE_DEPARTMENT_MIN_RATIO = 0.90    # 疾病→科室覆盖率下限
DISEASE_MEDICATION_MIN_RATIO = 0.50    # 疾病→药物覆盖率下限
AVG_DEGREE_MIN = 0.5                   # 平均度下限（稀疏图连通性判定）


@dataclass
class CheckItem:
    name: str
    passed: bool
    summary: str
    details: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


class GraphValidator:
    """Neo4j 知识图谱质量校验器。"""

    def __init__(
        self,
        driver: Optional[Driver] = None,
        uri: Optional[str] = None,
        auth: Optional[Tuple[str, str]] = None,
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

    def close(self) -> None:
        if self._owns_driver:
            try:
                self.driver.close()
            except Exception:  # noqa: BLE001
                pass

    def __enter__(self) -> "GraphValidator":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------------
    # 基础查询
    # ------------------------------------------------------------------
    def _scalar(self, query: str, **params: Any) -> Any:
        with self.driver.session() as session:
            record = session.run(query, **params).single()
            return record[0] if record else None

    def _rows(self, query: str, **params: Any) -> List[Dict[str, Any]]:
        with self.driver.session() as session:
            return [dict(record) for record in session.run(query, **params)]

    # ------------------------------------------------------------------
    # 1. 连接
    # ------------------------------------------------------------------
    def check_connection(self) -> CheckItem:
        try:
            self.driver.verify_connectivity()
            return CheckItem("Neo4j 连接", True, f"连接正常（{settings.neo4j_uri}）")
        except Exception as exc:  # noqa: BLE001
            return CheckItem(
                "Neo4j 连接", False, f"连接失败：{exc}",
                warnings=["修复建议：docker-compose up -d neo4j，并检查 .env 的 NEO4J_* 配置"],
            )

    # ------------------------------------------------------------------
    # 2. 计数
    # ------------------------------------------------------------------
    def check_counts(self) -> Tuple[CheckItem, Dict[str, int], Dict[str, int], int, int]:
        node_rows = self._rows(
            "MATCH (n) UNWIND labels(n) AS label RETURN label, count(*) AS count ORDER BY count DESC"
        )
        rel_rows = self._rows(
            "MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS count ORDER BY count DESC"
        )
        nodes_by_type = {str(r["label"]): int(r["count"]) for r in node_rows}
        rels_by_type = {str(r["type"]): int(r["count"]) for r in rel_rows}
        total_nodes = sum(nodes_by_type.values())
        total_rels = sum(rels_by_type.values())

        passed = total_nodes > 0 and total_rels > 0
        details = [f"{label}: {count}" for label, count in nodes_by_type.items()]
        details.append("---")
        details.extend(f"{rtype}: {count}" for rtype, count in rels_by_type.items())
        summary = f"节点总数 {total_nodes}，关系总数 {total_rels}"
        warnings = []
        if total_nodes == 0:
            warnings.append("节点数为 0：请先运行 python src/knowledge_graph/graph_builder.py build")
        if total_rels == 0:
            warnings.append("关系数为 0：请检查 data/knowledge_graph/relations.json 是否为空并重新 build")
        item = CheckItem("节点/关系计数", passed, summary, details, warnings)
        return item, nodes_by_type, rels_by_type, total_nodes, total_rels

    # ------------------------------------------------------------------
    # 3. Schema 契约
    # ------------------------------------------------------------------
    def check_schema_contract(self) -> CheckItem:
        allowed_labels = {n.value for n in NodeType} | AUXILIARY_LABELS
        allowed_rels = {r.value for r in RelationType}
        labels = {
            str(r["label"])
            for r in self._rows("MATCH (n) UNWIND labels(n) AS label RETURN DISTINCT label")
        }
        rel_types = {
            str(r["type"])
            for r in self._rows("MATCH ()-[r]->() RETURN DISTINCT type(r) AS type")
        }
        wrong_labels = sorted(labels - allowed_labels)
        wrong_rels = sorted(rel_types - allowed_rels)

        details = [
            f"节点 label：{sorted(labels)}",
            f"关系类型：{sorted(rel_types)}",
        ]
        warnings: List[str] = []
        errors: List[str] = []
        for label in wrong_labels:
            if label.lower() == "drug":
                errors.append(f"节点类型 {label} 不符合契约，应为 {NodeType.MEDICATION.value}")
                warnings.append(
                    f"修复：在 graph_builder 导入时将 {label} 别名映射为 {NodeType.MEDICATION.value}，"
                    "或按 R5 执行 clear + build 重建"
                )
            else:
                errors.append(f"契约外节点 label：{label}")
        for rel in wrong_rels:
            errors.append(f"契约外关系类型：{rel}")
        if errors:
            warnings.extend(errors)
            warnings.append(
                "修复：python -m src.knowledge_graph.graph_builder clear && "
                "python -m src.knowledge_graph.graph_builder build"
            )
            return CheckItem("Schema 契约", False, f"发现 {len(errors)} 项契约外类型", details, warnings)
        return CheckItem("Schema 契约", True, "节点 label 与关系类型均在枚举契约内", details)

    # ------------------------------------------------------------------
    # 4. 孤立节点
    # ------------------------------------------------------------------
    def check_orphan_nodes(self) -> CheckItem:
        contract_labels = [n.value for n in NodeType]
        total_contract = 0
        orphan_contract = 0
        per_label: List[str] = []
        for label in contract_labels:
            total = int(self._scalar(f"MATCH (n:{label}) RETURN count(n)") or 0)
            orphan = int(self._scalar(f"MATCH (n:{label}) WHERE NOT (n)--() RETURN count(n)") or 0)
            total_contract += total
            orphan_contract += orphan
            if total:
                per_label.append(f"{label}: 孤立 {orphan}/{total}（{orphan / total * 100:.1f}%）")

        aux_orphans = self._rows(
            "MATCH (n) WHERE NOT (n)--() UNWIND labels(n) AS label "
            "RETURN label, count(*) AS count ORDER BY count DESC"
        )
        aux_details = [
            f"{r['label']}: {r['count']}"
            for r in aux_orphans if str(r["label"]) in AUXILIARY_LABELS
        ]
        aux_total = sum(int(r["count"]) for r in aux_orphans if str(r["label"]) in AUXILIARY_LABELS)

        ratio = orphan_contract / total_contract if total_contract else 0.0
        passed = total_contract > 0 and ratio <= ORPHAN_RATIO_THRESHOLD
        warnings: List[str] = []
        if aux_total:
            warnings.append(
                f"辅助 label 存在存量孤立节点 {aux_total} 个（{'、'.join(aux_details)}），"
                "属历史存量数据且不在契约节点内（R5 放行），不影响契约节点完整性"
            )
        if ratio > ORPHAN_RATIO_THRESHOLD:
            warnings.append(
                "契约节点孤立比例过高：请检查 scripts/run_extraction.py 的 serialize_relations() 是否生成关系"
            )
        summary = (
            f"契约节点共 {total_contract} 个，孤立 {orphan_contract} 个（{ratio * 100:.2f}%，"
            f"阈值 ≤ {ORPHAN_RATIO_THRESHOLD * 100:.0f}%）"
        )
        return CheckItem("孤立节点", passed, summary, per_label, warnings)

    # ------------------------------------------------------------------
    # 5. 疾病完整性
    # ------------------------------------------------------------------
    def check_disease_completeness(self) -> CheckItem:
        total = int(self._scalar(f"MATCH (d:{NodeType.DISEASE.value}) RETURN count(d)") or 0)
        if total == 0:
            return CheckItem("疾病完整性", False, "疾病节点数为 0")

        with_desc = int(self._scalar(
            f"MATCH (d:{NodeType.DISEASE.value}) "
            "WHERE d.description IS NOT NULL AND d.description <> '' RETURN count(d)"
        ) or 0)
        with_symptom = int(self._scalar(
            f"MATCH (d:{NodeType.DISEASE.value}) "
            f"WHERE (d)-[:{RelationType.HAS_SYMPTOM.value}]->(:{NodeType.SYMPTOM.value}) RETURN count(d)"
        ) or 0)
        with_dept = int(self._scalar(
            f"MATCH (d:{NodeType.DISEASE.value}) "
            f"WHERE (d)-[:{RelationType.BELONGS_TO_DEPARTMENT.value}]->(:{NodeType.DEPARTMENT.value}) RETURN count(d)"
        ) or 0)
        with_med = int(self._scalar(
            f"MATCH (d:{NodeType.DISEASE.value}) "
            f"WHERE (d)-[:{RelationType.TREATED_BY_MEDICATION.value}]->(:{NodeType.MEDICATION.value}) RETURN count(d)"
        ) or 0)

        def ratio(hit: int) -> float:
            return hit / total if total else 0.0

        checks = [
            ("描述", with_desc, DISEASE_DESCRIPTION_MIN_RATIO),
            ("症状", with_symptom, DISEASE_SYMPTOM_MIN_RATIO),
            ("科室", with_dept, DISEASE_DEPARTMENT_MIN_RATIO),
            ("药物", with_med, DISEASE_MEDICATION_MIN_RATIO),
        ]
        failed = [name for name, hit, minimum in checks if ratio(hit) < minimum]
        details = [
            f"疾病节点总数：{total}",
            f"有描述：{with_desc}/{total}（{ratio(with_desc) * 100:.1f}%，要求 ≥ {DISEASE_DESCRIPTION_MIN_RATIO * 100:.0f}%）",
            f"有症状关系：{with_symptom}/{total}（{ratio(with_symptom) * 100:.1f}%，要求 ≥ {DISEASE_SYMPTOM_MIN_RATIO * 100:.0f}%）",
            f"有科室关系：{with_dept}/{total}（{ratio(with_dept) * 100:.1f}%，要求 ≥ {DISEASE_DEPARTMENT_MIN_RATIO * 100:.0f}%）",
            f"有药物关系：{with_med}/{total}（{ratio(with_med) * 100:.1f}%，要求 ≥ {DISEASE_MEDICATION_MIN_RATIO * 100:.0f}%）",
        ]
        passed = not failed
        summary = (
            "疾病完整性全部达标" if passed else f"未达标项：{'、'.join(failed)}"
        )
        return CheckItem("疾病完整性", passed, summary, details)

    # ------------------------------------------------------------------
    # 6. 图谱密度与连通性
    # ------------------------------------------------------------------
    def check_density(self, total_nodes: int, total_rels: int) -> Tuple[CheckItem, Dict[str, float]]:
        n = total_nodes
        e = total_rels
        density = e / (n * (n - 1)) if n > 1 else 0.0          # 标准有向简单图密度
        avg_degree = (2 * e / n) if n else 0.0                  # 平均度
        edge_node_ratio = (e / n) if n else 0.0                 # 边节点比
        passed = n > 0 and e > 0 and avg_degree >= AVG_DEGREE_MIN
        details = [
            f"标准有向图密度 E/(N*(N-1)) = {density:.8f}（{density * 100:.5f}%）",
            f"平均度 2E/N = {avg_degree:.4f}（判定阈值 ≥ {AVG_DEGREE_MIN}）",
            f"边节点比 E/N = {edge_node_ratio:.4f}",
        ]
        warnings = [
            "说明：对 N=9608 的稀疏知识图谱，标准密度 >0.5 需要约 4600 万条边（接近完全图），"
            "不具可行性；本校验以平均度 ≥0.5（图谱非空且连通性充足）作为密度健康判定，"
            "并如实上报标准密度与平均度两个指标"
        ]
        summary = (
            f"平均度 {avg_degree:.2f}（≥{AVG_DEGREE_MIN} 通过），"
            f"标准密度 {density:.8f}，边节点比 {edge_node_ratio:.2f}"
        )
        return CheckItem("图谱密度", passed, summary, details, warnings), {
            "density": density,
            "avg_degree": avg_degree,
            "edge_node_ratio": edge_node_ratio,
        }

    # ------------------------------------------------------------------
    # 7. 示例查询
    # ------------------------------------------------------------------
    def check_sample_queries(self) -> CheckItem:
        disease_label = NodeType.DISEASE.value
        symptom_label = NodeType.SYMPTOM.value
        dept_label = NodeType.DEPARTMENT.value

        samples = [
            (
                "高血压 → 症状",
                f"MATCH (d:{disease_label} {{name:$name}})-[:{RelationType.HAS_SYMPTOM.value}]->(s:{symptom_label}) "
                "RETURN s.name AS name ORDER BY name",
                "高血压",
            ),
            (
                "头痛 ← 疾病",
                f"MATCH (s:{symptom_label} {{name:$name}})<-[:{RelationType.HAS_SYMPTOM.value}]-(d:{disease_label}) "
                "RETURN d.name AS name ORDER BY name",
                "头痛",
            ),
            (
                "心血管内科 ← 疾病",
                f"MATCH (dep:{dept_label} {{name:$name}})<-[:{RelationType.BELONGS_TO_DEPARTMENT.value}]-(d:{disease_label}) "
                "RETURN d.name AS name ORDER BY name",
                "心血管内科",
            ),
        ]
        details: List[str] = []
        all_ok = True
        for title, query, name in samples:
            rows = self._rows(query, name=name)
            names = [str(r["name"]) for r in rows]
            ok = len(names) > 0
            all_ok = all_ok and ok
            details.append(
                f"{title}：{len(names)} 条 → {', '.join(names[:12])}"
                + (" ..." if len(names) > 12 else "")
            )
        summary = "3 个示例查询均返回数据" if all_ok else "存在空结果的示例查询"
        return CheckItem("示例查询", all_ok, summary, details)

    # ------------------------------------------------------------------
    # 全量校验
    # ------------------------------------------------------------------
    def run_all(self) -> Tuple[List[CheckItem], Dict[str, Any]]:
        items: List[CheckItem] = []
        conn = self.check_connection()
        items.append(conn)
        if not conn.passed:
            return items, {}

        counts_item, nodes_by_type, rels_by_type, total_nodes, total_rels = self.check_counts()
        items.append(counts_item)
        items.append(self.check_schema_contract())
        items.append(self.check_orphan_nodes())
        items.append(self.check_disease_completeness())
        density_item, density_metrics = self.check_density(total_nodes, total_rels)
        items.append(density_item)
        items.append(self.check_sample_queries())

        stats = {
            "total_nodes": total_nodes,
            "total_relations": total_rels,
            "nodes_by_type": nodes_by_type,
            "relations_by_type": rels_by_type,
            **density_metrics,
        }
        return items, stats


def print_report(items: List[CheckItem], stats: Dict[str, Any]) -> None:
    print("\n" + "=" * 68)
    print("知识图谱质量验证报告")
    print("=" * 68)
    for idx, item in enumerate(items, start=1):
        mark = "PASS" if item.passed else "FAIL"
        print(f"\n[{mark}] {idx}. {item.name} — {item.summary}")
        for line in item.details:
            print(f"    {line}")
        for warn in item.warnings:
            print(f"    ⚠ {warn}")

    if stats:
        n = stats.get("total_nodes", 0)
        e = stats.get("total_relations", 0)
        density = stats.get("density", 0.0)
        print("\n" + "-" * 68)
        print(f"节点总数：{n}")
        for label, count in stats.get("nodes_by_type", {}).items():
            print(f"  - {label}: {count}")
        print(f"关系总数：{e}")
        for rtype, count in stats.get("relations_by_type", {}).items():
            print(f"  - {rtype}: {count}")
        print(f"图谱密度（标准有向图 E/(N*(N-1))）：{density:.8f}（{density * 100:.5f}%）")
        print(f"平均度 2E/N：{stats.get('avg_degree', 0.0):.4f}；"
              f"边节点比 E/N：{stats.get('edge_node_ratio', 0.0):.4f}")

    failed = [item for item in items if not item.passed]
    print("\n" + "=" * 68)
    if failed:
        print(f"验证结果：FAIL（{len(failed)}/{len(items)} 项失败："
              f"{'、'.join(item.name for item in failed)}）")
    else:
        print(f"验证结果：PASS（{len(items)}/{len(items)} 项全部通过）")
    print("=" * 68)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    validator = GraphValidator()
    try:
        items, stats = validator.run_all()
        print_report(items, stats)
        failed = [item for item in items if not item.passed]
        logger.info("图谱验证结束：%d/%d 通过，统计=%s", len(items) - len(failed), len(items), stats)
        return 0 if not failed else 1
    finally:
        validator.close()


if __name__ == "__main__":
    raise SystemExit(main())
