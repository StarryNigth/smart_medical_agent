"""契约验收器（TDD 第 0 章 R1 / R3 / R4 / R5 自动化检查）。

用法::

    python scripts/check_contracts.py            # 运行全部检查（R1 + R3 + R4 + R5）
    python scripts/check_contracts.py --r1       # 仅 R1 单一事实来源
    python scripts/check_contracts.py --r3       # 仅 R3 前后端字段契约
    python scripts/check_contracts.py --r4       # 仅 R4 索引与嵌入契约
    python scripts/check_contracts.py --r5       # 仅 R5 数据即产物
    python scripts/check_contracts.py --no-db    # 跳过 R5 的 Neo4j 数据库检查

退出码：0 = 全绿；1 = 存在错误。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings  # noqa: E402
from src.knowledge_graph.schema import (  # noqa: E402
    NodeType,
    RelationType,
)

CODE_EXTS = {".py", ".js", ".ts", ".vue"}
SCAN_DIRS = ["src", "scripts", "crawler", "config", "frontend"]
SKIP_DIRS = {"__pycache__", "node_modules", ".git", "dist", ".venv", "venv"}
AUXILIARY_NODE_LABELS = {"Treatment", "MedicalConcept"}  # TDD R5 辅助 label 放行

ENTITIES_FILE = PROJECT_ROOT / "data" / "knowledge_graph" / "entities.json"
RELATIONS_FILE = PROJECT_ROOT / "data" / "knowledge_graph" / "relations.json"
INDEX_FILE = PROJECT_ROOT / "data" / "indexes" / "faiss.index"
INDEX_ENTITIES_FILE = PROJECT_ROOT / "data" / "indexes" / "entities.json"
API_MODELS_FILE = PROJECT_ROOT / "src" / "api" / "models.py"
FRONTEND_SRC_DIR = PROJECT_ROOT / "frontend" / "src"


class CheckResult:
    def __init__(self, rule: str, title: str):
        self.rule = rule
        self.title = title
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.notes: List[str] = []

    @property
    def passed(self) -> bool:
        return not self.errors

    def error(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def note(self, msg: str) -> None:
        self.notes.append(msg)


def _iter_code_files() -> List[Path]:
    files: List[Path] = []
    for dirname in SCAN_DIRS:
        base = PROJECT_ROOT / dirname
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if not path.is_file() or path.suffix not in CODE_EXTS:
                continue
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            if path.resolve() == Path(__file__).resolve():
                continue  # 不扫描验收器自身（其中包含用于检测的规则字面量）
            files.append(path)
    return files


def _rel(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


# ===========================================================================
# R1 单一事实来源
# ===========================================================================
def check_r1() -> CheckResult:
    res = CheckResult("R1", "单一事实来源（类型名唯一主人 / 枚举位置）")
    files = _iter_code_files()

    # 1) 历史错误名扫描
    wrong_belong = "BELONG" + "_TO_" + "DEPARTMENT"
    wrong_treated_drug = "TREATED" + "_BY_" + "DRUG"
    wrong_treated_re = re.compile("TREATED" + "_BY(?!_MEDICATION)")
    for path in files:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:  # noqa: BLE001
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if wrong_belong in line:
                res.error(f"{_rel(path)}:{lineno} 出现历史错误名 {wrong_belong}（应为 BELONGS_TO_DEPARTMENT）")
            if wrong_treated_drug in line:
                res.error(f"{_rel(path)}:{lineno} 出现历史错误名 {wrong_treated_drug}（应为 TREATED_BY_MEDICATION）")
            if wrong_treated_re.search(line) and wrong_treated_drug not in line:
                res.error(f"{_rel(path)}:{lineno} 出现不完整的 TREATED_BY 关系名（应为 TREATED_BY_MEDICATION）")

    # 2) 枚举定义位置检查：只允许 schema.py（及未来 state.py）定义 Enum
    allowed_enum_files = {
        "src/knowledge_graph/schema.py",
        "src/agents/state.py",
    }
    enum_class_re = re.compile(r"class\s+\w+\s*\(([^)]*)\)\s*:")
    for path in files:
        if path.suffix != ".py":
            continue
        rel = _rel(path)
        if rel in allowed_enum_files:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), start=1):
            m = enum_class_re.search(line)
            if m and re.search(r"\b(Enum|StrEnum|IntEnum|Flag|IntFlag)\b", m.group(1)):
                res.error(f"{rel}:{lineno} 在非契约文件定义了 Enum（只允许 schema.py / state.py）")

    # 3) 未知名字扫描（告警）：代码字符串字面量中的 SCREAMING_SNAKE 名字
    known_type_names: Set[str] = {n.value for n in NodeType} | {r.value for r in RelationType}
    string_snake_re = re.compile(r"""['"]([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)['"]""")
    known_non_type = {
        "UTF-8", "GB18030", "GBK", "ISO-8859-1",
        "GET", "POST", "PUT", "DELETE", "PATCH",
        "HEAD", "OPTIONS", "TRACE", "CONNECT",
    }
    seen_unknown: Set[str] = set()
    for path in files:
        if path.suffix != ".py":
            continue
        rel = _rel(path)
        text = path.read_text(encoding="utf-8", errors="ignore")
        in_all_block = False
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("__all__"):
                in_all_block = "]" not in stripped
                continue
            if in_all_block:
                if "]" in stripped:
                    in_all_block = False
                continue
            for m in string_snake_re.finditer(line):
                token = m.group(1)
                if token in known_type_names or token in known_non_type:
                    continue
                if token not in seen_unknown:
                    seen_unknown.add(token)
                    res.warn(f"{rel}:{lineno} 字符串中出现枚举之外的 SCREAMING_SNAKE 名字：{token}")

    if not files:
        res.note("未发现待扫描代码文件")
    else:
        res.note(f"已扫描 {len(files)} 个代码文件；节点类型 {len(list(NodeType))} 种、关系类型 {len(list(RelationType))} 种")
    return res


# ===========================================================================
# R3 前后端字段契约
# ===========================================================================
def check_r3() -> CheckResult:
    res = CheckResult("R3", "前后端字段契约（models.py ↔ frontend）")
    if not API_MODELS_FILE.exists() or not FRONTEND_SRC_DIR.exists():
        missing = []
        if not API_MODELS_FILE.exists():
            missing.append("src/api/models.py")
        if not FRONTEND_SRC_DIR.exists():
            missing.append("frontend/src/")
        res.note(f"跳过：{' / '.join(missing)} 尚未生成")
        return res

    models_text = API_MODELS_FILE.read_text(encoding="utf-8", errors="ignore")
    model_fields: Set[str] = set()
    current_is_model = False
    for line in models_text.splitlines():
        m_class = re.match(r"^class\s+\w+\s*\(([^)]*)\)\s*:", line)
        if m_class:
            current_is_model = "BaseModel" in m_class.group(1)
            continue
        if current_is_model:
            m_field = re.match(r"^\s{4}(\w+)\s*:\s*[^=]+(?:=|$)", line)
            if m_field and not m_field.group(1).startswith("_"):
                model_fields.add(m_field.group(1))

    used_fields: Set[str] = set()
    for path in FRONTEND_SRC_DIR.rglob("*"):
        if not path.is_file() or path.suffix not in {".js", ".vue", ".ts"}:
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for m in re.finditer(r"\bdata\.(\w+)", text):
            field = m.group(1)
            used_fields.add(field)
            if field not in model_fields:
                res.error(f"{_rel(path)} 引用 data.{field}，但 src/api/models.py 未定义该字段")

    for field in sorted(model_fields - used_fields):
        res.warn(f"models.py 字段 {field} 未被前端消费")

    res.note(f"models 字段 {len(model_fields)} 个，前端引用字段 {len(used_fields)} 个")
    return res


# ===========================================================================
# R4 索引与嵌入契约
# ===========================================================================
def check_r4() -> CheckResult:
    res = CheckResult("R4", "索引与嵌入契约（维度 1024 / entries 对齐）")
    if not INDEX_FILE.exists() or not INDEX_ENTITIES_FILE.exists():
        res.note("跳过：data/indexes/faiss.index 或 data/indexes/entities.json 尚未构建")
        return res

    try:
        import faiss  # type: ignore

        index = faiss.read_index(str(INDEX_FILE))
    except Exception as exc:  # noqa: BLE001
        res.error(f"读取 FAISS 索引失败：{exc}")
        return res

    try:
        entities = json.loads(INDEX_ENTITIES_FILE.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        res.error(f"读取 data/indexes/entities.json 失败：{exc}")
        return res

    model_dir = Path(settings.embedding_model_path)
    if not model_dir.is_absolute():
        model_dir = PROJECT_ROOT / model_dir
    config_path = model_dir / "config.json"
    hidden_size = None
    if config_path.exists():
        try:
            hidden_size = int(json.loads(config_path.read_text(encoding="utf-8")).get("hidden_size"))
        except Exception as exc:  # noqa: BLE001
            res.error(f"读取模型 config.json 失败：{exc}")
    else:
        res.warn(f"未找到 BGE-M3 配置：{config_path}")

    if hidden_size is not None and index.d != hidden_size:
        res.error(f"索引维度 {index.d} != 模型 hidden_size {hidden_size}")
    if hidden_size is not None and hidden_size != 1024:
        res.error(f"嵌入维度契约要求 1024，模型 config.json 为 {hidden_size}")
    if len(entities) != index.ntotal:
        res.error(f"len(entities.json)={len(entities)} != index.ntotal={index.ntotal}")
    for idx, item in enumerate(entities[:2000]):
        if not isinstance(item, dict) or not {"name", "type", "data"}.issubset(item.keys()):
            res.error(f"entities.json 第 {idx} 条缺少契约键（需 name/type/data）")
            break

    res.note(f"index.d={index.d}，ntotal={index.ntotal}，entities={len(entities)}")
    return res


# ===========================================================================
# R5 数据即产物（抽取产物 + Neo4j 图内容 ⊆ 枚举）
# ===========================================================================
def _check_json_types(res: CheckResult, file_path: Path, kind: str) -> Set[str]:
    """校验抽取产物 JSON 中的类型集合 ⊆ 枚举；返回出现过的类型集合。"""
    allowed_labels = {n.value for n in NodeType} | AUXILIARY_NODE_LABELS
    allowed_rels = {r.value for r in RelationType}
    seen: Set[str] = set()
    if not file_path.exists():
        res.note(f"{_rel(file_path)} 尚不存在，跳过抽取产物检查")
        return seen
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        res.error(f"读取 {_rel(file_path)} 失败：{exc}")
        return seen
    if not isinstance(payload, list):
        res.error(f"{_rel(file_path)} 顶层应为列表")
        return seen

    for idx, item in enumerate(payload):
        if kind == "entity":
            t = item.get("type")
            allowed = allowed_labels
            cypher_kind = "节点 label"
        else:
            t = item.get("type")
            allowed = allowed_rels
            cypher_kind = "关系类型"
        if t is None:
            res.error(f"{_rel(file_path)} 第 {idx} 条缺少 type 字段")
            continue
        seen.add(str(t))
        if t not in allowed:
            res.error(
                f"{_rel(file_path)} 第 {idx} 条出现契约外的{cypher_kind}：{t}；"
                "修复：清空并重建（clear + build），禁止迁移补丁"
            )
    return seen


def check_r5(no_db: bool = False) -> CheckResult:
    res = CheckResult("R5", "数据即产物（抽取产物与 Neo4j 图内容 ⊆ 枚举）")
    allowed_labels = {n.value for n in NodeType} | AUXILIARY_NODE_LABELS
    allowed_rels = {r.value for r in RelationType}

    seen_entities = _check_json_types(res, ENTITIES_FILE, "entity")
    seen_relations = _check_json_types(res, RELATIONS_FILE, "relation")

    if seen_entities:
        missing_entities = sorted({n.value for n in NodeType} - seen_entities)
        if missing_entities:
            res.warn(f"抽取产物缺少节点类型（子集属正常）：{missing_entities}")
    if seen_relations:
        missing_relations = sorted({r.value for r in RelationType} - seen_relations)
        if missing_relations:
            res.warn(f"抽取产物缺少关系类型（子集属正常）：{missing_relations}")

    if no_db:
        res.note("--no-db：跳过 Neo4j 数据库校验")
        return res

    try:
        from neo4j import GraphDatabase
        from neo4j.exceptions import Neo4jError

        driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
        )
        try:
            driver.verify_connectivity()
            with driver.session() as session:
                labels = {
                    str(record["label"])
                    for record in session.run(
                        "MATCH (n) UNWIND labels(n) AS label RETURN DISTINCT label"
                    )
                }
                rel_types = {
                    str(record["type"])
                    for record in session.run(
                        "MATCH ()-[r]->() RETURN DISTINCT type(r) AS type"
                    )
                }
        finally:
            driver.close()
    except Exception as exc:  # noqa: BLE001
        res.error(
            f"无法连接 Neo4j（{settings.neo4j_uri}）：{exc}；"
            "修复建议：docker-compose up -d neo4j，或加 --no-db 跳过数据库检查"
        )
        return res

    extra_labels = sorted(labels - allowed_labels)
    extra_rels = sorted(rel_types - allowed_rels)
    if extra_labels:
        res.error(
            f"Neo4j 出现契约外节点 label：{extra_labels}；"
            "修复：python -m src.knowledge_graph.graph_builder clear && build"
        )
    if extra_rels:
        res.error(
            f"Neo4j 出现契约外关系类型：{extra_rels}；"
            "修复：python -m src.knowledge_graph.graph_builder clear && build"
        )

    missing_db_labels = sorted({n.value for n in NodeType} - labels)
    missing_db_rels = sorted({r.value for r in RelationType} - rel_types)
    if missing_db_labels:
        res.warn(f"Neo4j 当前缺少节点 label（子集属正常）：{missing_db_labels}")
    if missing_db_rels:
        res.warn(f"Neo4j 当前缺少关系类型（子集属正常）：{missing_db_rels}")

    res.note(f"抽取产物实体类型 {sorted(seen_entities)}；关系类型 {sorted(seen_relations)}")
    res.note(f"Neo4j 现有 label {sorted(labels)}；关系类型 {sorted(rel_types)}")
    return res


# ===========================================================================
# 主流程
# ===========================================================================
def _print_result(res: CheckResult) -> None:
    mark = "PASS" if res.passed else "FAIL"
    print(f"\n[{mark}] {res.rule} {res.title}")
    for note in res.notes:
        print(f"  ℹ {note}")
    for warn in res.warnings:
        print(f"  ⚠ {warn}")
    for err in res.errors:
        print(f"  ✗ {err}")


def main(argv: List[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(description="智慧问诊Agent系统 - 契约验收器（R1/R3/R4/R5）")
    parser.add_argument("--r1", action="store_true", help="检查 R1 单一事实来源")
    parser.add_argument("--r3", action="store_true", help="检查 R3 前后端字段契约")
    parser.add_argument("--r4", action="store_true", help="检查 R4 索引与嵌入契约")
    parser.add_argument("--r5", action="store_true", help="检查 R5 数据即产物")
    parser.add_argument("--no-db", action="store_true", help="跳过 R5 的 Neo4j 数据库检查")
    parser.add_argument("--all", action="store_true", help="运行全部检查（默认）")
    args = parser.parse_args(argv)

    selected = args.all or not any([args.r1, args.r3, args.r4, args.r5])
    results: List[CheckResult] = []
    if selected or args.r1:
        results.append(check_r1())
    if selected or args.r3:
        results.append(check_r3())
    if selected or args.r4:
        results.append(check_r4())
    if selected or args.r5:
        results.append(check_r5(no_db=args.no_db))

    for res in results:
        _print_result(res)

    failed = [r for r in results if not r.passed]
    print("\n" + "=" * 60)
    if failed:
        print(f"验收失败：{len(failed)}/{len(results)} 项未通过（{'、'.join(r.rule for r in failed)}）")
        print("=" * 60)
        return 1
    print(f"验收全绿：{len(results)}/{len(results)} 项通过")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
