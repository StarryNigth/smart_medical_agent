"""知识图谱 Schema 契约（R1 单一事实来源）。

本模块是项目中**节点类型 / 关系类型 / 关键值域枚举**的唯一主人：
- ``NodeType``：8 种图节点 label；
- ``RelationType``：12 种图关系类型；
- ``DiseaseRelationType``：疾病间关联语义（抽取字段，不落图关系）；
- ``SeverityLevel``：严重程度值域（low / medium / high）。

其他模块（抽取 schema、建图模板、查询语句、Cypher 拼装）一律 import 本模块枚举，
使用 ``.value`` 拼装字符串，禁止在别处手写类型名字符串，也禁止定义新的 Enum。

用法::

    python src/knowledge_graph/schema.py   # 模块自检，失败退出码非 0
"""

from __future__ import annotations

from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SCHEMA_CYPHER_PATH = PROJECT_ROOT / "scripts" / "schema.cypher"


# ===========================================================================
# 节点类型（8 种）
# ===========================================================================
class NodeType(StrEnum):
    """知识图谱节点 label（唯一事实来源）。"""

    DISEASE = "Disease"
    SYMPTOM = "Symptom"
    MEDICATION = "Medication"
    DEPARTMENT = "Department"
    BODY_PART = "BodyPart"
    EXAMINATION = "Examination"
    FOOD = "Food"
    PRECAUTION = "Precaution"


# ===========================================================================
# 关系类型（12 种）
# ===========================================================================
class RelationType(StrEnum):
    """知识图谱关系类型（唯一事实来源）。"""

    HAS_SYMPTOM = "HAS_SYMPTOM"
    MAY_INDICATE = "MAY_INDICATE"
    BELONGS_TO_DEPARTMENT = "BELONGS_TO_DEPARTMENT"
    TREATED_BY_MEDICATION = "TREATED_BY_MEDICATION"
    TREATS_DISEASE = "TREATS_DISEASE"
    HAS_SIDE_EFFECT = "HAS_SIDE_EFFECT"
    INTERACTS_WITH = "INTERACTS_WITH"
    NEEDS_EXAMINATION = "NEEDS_EXAMINATION"
    AFFECTS_BODY_PART = "AFFECTS_BODY_PART"
    HANDLES_DISEASE = "HANDLES_DISEASE"
    RECOMMENDS_FOOD = "RECOMMENDS_FOOD"
    HAS_PRECAUTION = "HAS_PRECAUTION"


# ===========================================================================
# 值域枚举（唯一事实来源）
# ===========================================================================
class DiseaseRelationType(StrEnum):
    """疾病间关联语义（仅作为抽取字段，不落图关系，避免与图关系契约重名）。"""

    COMPLICATION = "complication"   # 并发症
    COMORBIDITY = "comorbidity"     # 合并症
    CAUSAL = "causal"               # 因果
    SIMILAR = "similar"             # 相似


class SeverityLevel(StrEnum):
    """严重程度值域（症状严重程度 / 药物相互作用严重程度）。"""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class DepartmentPriority(IntEnum):
    """疾病→科室关系的优先级值域（1=首选，2=次选）。"""

    PRIMARY = 1
    SECONDARY = 2


# ===========================================================================
# 节点属性契约
# ===========================================================================
# 每项：key（节点主键属性）、properties（属性列表）、unique（是否建唯一约束）、indexes（普通索引属性）
NODE_SCHEMAS: Dict[NodeType, Dict[str, Any]] = {
    NodeType.DISEASE: {
        "key": "name",
        "properties": ["name", "description", "icd_code", "aliases", "created_at", "updated_at"],
        "unique": True,
        "indexes": ["name", "icd_code"],
    },
    NodeType.SYMPTOM: {
        "key": "name",
        "properties": ["name", "description", "severity", "duration"],
        "unique": True,
        "indexes": ["name", "severity"],
    },
    NodeType.MEDICATION: {
        "key": "name",
        "properties": ["name", "category", "side_effects", "contraindications", "dosage"],
        "unique": True,
        "indexes": ["name", "category"],
    },
    NodeType.DEPARTMENT: {
        "key": "name",
        "properties": ["name", "description", "floor", "parent_department"],
        "unique": True,
        "indexes": ["name", "parent_department"],
    },
    NodeType.BODY_PART: {
        "key": "name",
        "properties": ["name", "description", "system"],
        "unique": True,
        "indexes": ["name", "system"],
    },
    NodeType.EXAMINATION: {
        "key": "name",
        "properties": ["name", "type", "purpose", "preparation"],
        "unique": True,
        "indexes": ["name", "type"],
    },
    NodeType.FOOD: {
        "key": "name",
        "properties": ["name", "type", "description"],
        "unique": True,
        "indexes": ["name", "type"],
    },
    # Precaution 主键属性是 content（没有 name），不设唯一约束，只索引 category
    NodeType.PRECAUTION: {
        "key": "content",
        "properties": ["content", "category", "importance"],
        "unique": False,
        "indexes": ["category"],
    },
}


# ===========================================================================
# 关系契约（12 种）
# ===========================================================================
RELATION_SCHEMAS: Dict[RelationType, Dict[str, Any]] = {
    RelationType.HAS_SYMPTOM: {
        "source": NodeType.DISEASE,
        "target": NodeType.SYMPTOM,
        "properties": ["frequency"],
        "description": "疾病-症状",
    },
    RelationType.MAY_INDICATE: {
        "source": NodeType.SYMPTOM,
        "target": NodeType.DISEASE,
        "properties": ["probability"],
        "description": "症状-疾病（历史反向关系）",
    },
    RelationType.BELONGS_TO_DEPARTMENT: {
        "source": NodeType.DISEASE,
        "target": NodeType.DEPARTMENT,
        "properties": ["priority"],
        "description": "疾病-科室",
    },
    RelationType.TREATED_BY_MEDICATION: {
        "source": NodeType.DISEASE,
        "target": NodeType.MEDICATION,
        "properties": ["evidence_level", "is_first_line"],
        "description": "疾病-药物",
    },
    RelationType.TREATS_DISEASE: {
        "source": NodeType.MEDICATION,
        "target": NodeType.DISEASE,
        "properties": [],
        "description": "药物-疾病（历史反向关系）",
    },
    RelationType.HAS_SIDE_EFFECT: {
        "source": NodeType.MEDICATION,
        "target": NodeType.SYMPTOM,
        "properties": ["frequency"],
        "description": "药物-副作用",
    },
    RelationType.INTERACTS_WITH: {
        "source": NodeType.MEDICATION,
        "target": NodeType.MEDICATION,
        "properties": ["severity", "description"],
        "description": "药物-药物相互作用",
    },
    RelationType.NEEDS_EXAMINATION: {
        "source": NodeType.DISEASE,
        "target": NodeType.EXAMINATION,
        "properties": ["necessity"],
        "description": "疾病-检查",
    },
    RelationType.AFFECTS_BODY_PART: {
        "source": NodeType.DISEASE,
        "target": NodeType.BODY_PART,
        "properties": [],
        "description": "疾病-身体部位",
    },
    RelationType.HANDLES_DISEASE: {
        "source": NodeType.DEPARTMENT,
        "target": NodeType.DISEASE,
        "properties": [],
        "description": "科室-疾病（历史反向关系）",
    },
    RelationType.RECOMMENDS_FOOD: {
        "source": NodeType.DISEASE,
        "target": NodeType.FOOD,
        "properties": ["recommendation_type"],
        "description": "疾病-饮食",
    },
    RelationType.HAS_PRECAUTION: {
        "source": NodeType.DISEASE,
        "target": NodeType.PRECAUTION,
        "properties": ["importance"],
        "description": "疾病-注意事项",
    },
}


# ===========================================================================
# 约束 / 索引 Cypher 生成（由 NODE_SCHEMAS 派生，禁止手写语句）
# ===========================================================================
def constraint_name(node_type: NodeType, key: str) -> str:
    """唯一约束名称（统一小写命名）。"""
    return f"{node_type.value.lower()}_{key}_unique"


def index_name(node_type: NodeType, prop: str) -> str:
    """普通索引名称（统一小写命名）。"""
    return f"{node_type.value.lower()}_{prop}_idx"


def expected_constraint_names() -> List[str]:
    """当前契约期望存在的唯一约束名称列表。"""
    return [
        constraint_name(node_type, cfg["key"])
        for node_type, cfg in NODE_SCHEMAS.items()
        if cfg.get("unique")
    ]


def expected_index_names() -> List[str]:
    """当前契约期望存在的普通索引名称列表（不含唯一约束自动覆盖的 key 属性）。"""
    names: List[str] = []
    for node_type, cfg in NODE_SCHEMAS.items():
        key = cfg["key"]
        is_unique = bool(cfg.get("unique"))
        for prop in cfg.get("indexes", []):
            if is_unique and prop == key:
                continue
            names.append(index_name(node_type, prop))
    return names


def generate_constraint_cypher() -> List[str]:
    """根据 ``NODE_SCHEMAS`` 生成 Neo4j 唯一约束语句。"""
    statements: List[str] = []
    for node_type, cfg in NODE_SCHEMAS.items():
        if not cfg.get("unique"):
            continue
        label = node_type.value
        key = cfg["key"]
        stmt = (
            f"CREATE CONSTRAINT {constraint_name(node_type, key)} IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.{key} IS UNIQUE"
        )
        statements.append(stmt)
    return statements


def generate_index_cypher() -> List[str]:
    """根据 ``NODE_SCHEMAS`` 生成 Neo4j 普通索引语句。

    唯一约束会自动创建主键属性上的索引；这里跳过已被唯一约束覆盖的 key 属性，
    避免创建等价冗余索引。
    """
    statements: List[str] = []
    for node_type, cfg in NODE_SCHEMAS.items():
        label = node_type.value
        key = cfg["key"]
        is_unique = bool(cfg.get("unique"))
        for prop in cfg.get("indexes", []):
            if is_unique and prop == key:
                continue  # 唯一约束已覆盖该属性
            stmt = (
                f"CREATE INDEX {index_name(node_type, prop)} IF NOT EXISTS "
                f"FOR (n:{label}) ON (n.{prop})"
            )
            statements.append(stmt)
    return statements


def generate_schema_text() -> str:
    """生成给 LLM 使用的图谱 Schema 文本（节点 / 关系 / 属性）。"""
    lines: List[str] = ["节点类型（NodeType）："]
    for node_type, cfg in NODE_SCHEMAS.items():
        props = ", ".join(cfg["properties"])
        lines.append(f"- {node_type.value}: {props}")
    lines.append("")
    lines.append("关系类型（RelationType）：")
    for rel_type, cfg in RELATION_SCHEMAS.items():
        props = ", ".join(cfg.get("properties") or []) or "无"
        lines.append(
            f"- ({cfg['source'].value})-[:{rel_type.value}]->({cfg['target'].value}) "
            f"[{cfg['description']}] 关系属性: {props}"
        )
    return "\n".join(lines)


def relation_endpoints(rel_type: RelationType) -> Tuple[NodeType, NodeType]:
    """返回关系类型的 (源节点类型, 目标节点类型)。"""
    cfg = RELATION_SCHEMAS[rel_type]
    return cfg["source"], cfg["target"]


# ===========================================================================
# 模块自检（python src/knowledge_graph/schema.py）
# ===========================================================================
def generate_schema_cypher(include_header: bool = True) -> str:
    """生成完整 Schema 初始化 Cypher 脚本文本（约束在前、索引在后）。"""
    statements = generate_constraint_cypher() + generate_index_cypher()
    body = ";\n".join(statements) + ";\n"
    if not include_header:
        return body
    header = (
        "// ============================================================\n"
        "// 智慧问诊Agent系统 - Neo4j Schema 初始化脚本\n"
        "// 本文件由 src/knowledge_graph/schema.py 自动生成（单一事实来源 R1），请勿手改。\n"
        "// 用法：python -m src.knowledge_graph.schema_manager init\n"
        "//      或 cypher-shell -u neo4j -p <password> -f scripts/schema.cypher\n"
        f"// 节点类型 {len(NodeType)} 种；关系类型 {len(RelationType)} 种；"
        f"唯一约束 {len(generate_constraint_cypher())} 条；普通索引 {len(generate_index_cypher())} 条\n"
        "// ============================================================\n\n"
    )
    return header + body


def write_schema_cypher(path: Path | None = None) -> Path:
    """把初始化 Cypher 写入 ``scripts/schema.cypher``（幂等覆盖）。"""
    target = Path(path) if path is not None else SCHEMA_CYPHER_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(generate_schema_cypher(), encoding="utf-8")
    return target


def _self_check() -> int:
    errors: List[str] = []

    node_values = [n.value for n in NodeType]
    if len(node_values) != 8:
        errors.append(f"NodeType 应为 8 种，实际 {len(node_values)}")
    if NodeType.MEDICATION.value != "Medication":
        errors.append("药物节点 label 必须是 Medication")

    rel_values = [r.value for r in RelationType]
    if len(rel_values) != 12:
        errors.append(f"RelationType 应为 12 种，实际 {len(rel_values)}")
    if len(set(rel_values)) != len(rel_values):
        errors.append("RelationType 存在重复值")

    # 每个 RelationType 都有合法端点定义
    for rel in RelationType:
        if rel not in RELATION_SCHEMAS:
            errors.append(f"关系 {rel.value} 缺少端点定义")
            continue
        src, tgt = relation_endpoints(rel)
        if not isinstance(src, NodeType) or not isinstance(tgt, NodeType):
            errors.append(f"关系 {rel.value} 的端点不是 NodeType")

    # 每个 NodeType 都有属性定义，唯一约束只落在 key 上
    for node in NodeType:
        cfg = NODE_SCHEMAS.get(node)
        if not cfg:
            errors.append(f"节点 {node.value} 缺少属性定义")
            continue
        if cfg["key"] not in cfg["properties"]:
            errors.append(f"节点 {node.value} 的 key 不在 properties 中")
        if node is NodeType.PRECAUTION and cfg.get("unique"):
            errors.append("Precaution 主键是 content，不应建 name 唯一约束")

    constraints = generate_constraint_cypher()
    indexes = generate_index_cypher()
    if len(constraints) != 7:
        errors.append(f"唯一约束语句应覆盖 7 种有 name 主键的节点，实际 {len(constraints)}")
    if len(indexes) != 8:
        errors.append(f"普通索引语句应为 8 条（跳过唯一约束已覆盖的 key），实际 {len(indexes)}")
    if len(set(expected_constraint_names())) != len(constraints):
        errors.append("唯一约束名称存在重复")
    if len(set(expected_index_names())) != len(expected_index_names()):
        errors.append("索引名称存在重复")

    schema_text = generate_schema_text()
    for rel in RelationType:
        if rel.value not in schema_text:
            errors.append(f"schema 文本缺少关系 {rel.value}")

    if errors:
        print("[FAIL] schema.py 自检失败：")
        for err in errors:
            print(f"  - {err}")
        return 1
    print(
        f"[OK] schema.py 自检通过：{len(node_values)} 种节点、{len(rel_values)} 种关系、"
        f"{len(constraints)} 条唯一约束、{len(indexes)} 条索引"
    )
    return 0


def main() -> int:
    rc = _self_check()
    if rc == 0:
        try:
            path = write_schema_cypher()
            print(f"[OK] 已生成初始化脚本：{path}")
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] 写入 schema.cypher 失败：{exc}")
            return 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
