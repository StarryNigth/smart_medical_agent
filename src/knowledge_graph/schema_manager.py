"""Neo4j Schema 管理器（约束 / 索引的初始化与校验）。

职责：
- ``initialize_schema()``：执行 ``schema.py`` 派生的唯一约束与普通索引语句（幂等，
  ``IF NOT EXISTS``）；所有 Cypher 语句来自单一事实来源 ``schema.py``，禁止手写。
- ``validate_schema()``：查询 Neo4j 的 ``SHOW CONSTRAINTS`` / ``SHOW INDEXES``，
  核对契约要求的 7 条唯一约束 + 8 条普通索引是否全部存在且可用（ONLINE）。
- CLI::

    python -m src.knowledge_graph.schema_manager init    # 初始化并校验
    python -m src.knowledge_graph.schema_manager check   # 仅校验
    python src/knowledge_graph/schema_manager.py         # 等价于 init

TDD 契约：
- R1：节点/关系/约束名称均从 ``schema.py`` import，不在本文件手写类型名字符串；
- R5：Schema 属于代码契约的产物，可重复执行（幂等初始化）。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from neo4j import Driver, GraphDatabase
from neo4j.exceptions import Neo4jError, ServiceUnavailable

# 让 ``python src/knowledge_graph/schema_manager.py`` 从任意工作目录都能 import 项目包
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import settings  # noqa: E402
from src.common.logger import setup_logger  # noqa: E402
from src.knowledge_graph.schema import (  # noqa: E402
    NODE_SCHEMAS,
    RELATION_SCHEMAS,
    NodeType,
    expected_constraint_names,
    expected_index_names,
    generate_constraint_cypher,
    generate_index_cypher,
)

logger = setup_logger("knowledge_graph.schema_manager", "schema.log")


class SchemaManager:
    """Neo4j 约束与索引的统一管理入口。"""

    def __init__(
        self,
        driver: Optional[Driver] = None,
        uri: Optional[str] = None,
        auth: Optional[tuple] = None,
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

    # ------------------------------------------------------------------
    # 资源管理
    # ------------------------------------------------------------------
    def close(self) -> None:
        if self._owns_driver:
            try:
                self.driver.close()
            except Exception:  # noqa: BLE001
                pass

    def __enter__(self) -> "SchemaManager":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------
    def initialize_schema(self) -> Dict[str, Any]:
        """执行全部唯一约束 / 索引的 CREATE 语句（幂等）。

        Returns:
            ``{"executed": [语句...], "failed": [{"statement":..., "error":...}], "total": N}``
        """
        statements: List[str] = generate_constraint_cypher() + generate_index_cypher()
        executed: List[str] = []
        failed: List[Dict[str, str]] = []

        self.driver.verify_connectivity()
        with self.driver.session() as session:
            for idx, statement in enumerate(statements, start=1):
                try:
                    session.run(statement).consume()
                    executed.append(statement)
                    logger.info("[%d/%d] 执行成功：%s", idx, len(statements), statement)
                except Neo4jError as exc:
                    failed.append({"statement": statement, "error": str(exc)})
                    logger.error("[%d/%d] 执行失败：%s | %s", idx, len(statements), statement, exc)

        logger.info(
            "Schema 初始化完成：共 %d 条，成功 %d 条，失败 %d 条",
            len(statements), len(executed), len(failed),
        )
        return {"total": len(statements), "executed": executed, "failed": failed}

    # ------------------------------------------------------------------
    # 校验
    # ------------------------------------------------------------------
    @staticmethod
    def _fetch_schema_state(session) -> Optional[Tuple[Set[str], Dict[str, str]]]:
        """读取当前约束名称集合与索引 {name: state}；失败返回 None。"""
        try:
            existing_constraints = {
                str(record["name"])
                for record in session.run("SHOW CONSTRAINTS")
                if record["name"]
            }
            index_states: Dict[str, str] = {}
            for record in session.run("SHOW INDEXES"):
                name = record["name"]
                if name:
                    index_states[str(name)] = str(record.get("state", "") or "")
            return existing_constraints, index_states
        except Neo4jError as exc:
            logger.error("查询 Schema 失败：%s", exc)
            return None

    def validate_schema(self, timeout_seconds: float = 30.0) -> Dict[str, Any]:
        """校验契约要求的唯一约束与普通索引是否全部存在且索引 ONLINE。

        Neo4j 的约束/索引是异步创建的：初始化后立即查询可能短暂看不到或状态为
        POPULATING，因此这里轮询等待直到全部就绪或超时。
        """
        expected_constraints = set(expected_constraint_names())
        expected_indexes = set(expected_index_names())

        self.driver.verify_connectivity()
        deadline = time.time() + max(0.0, timeout_seconds)
        existing_constraints: Set[str] = set()
        index_states: Dict[str, str] = {}
        missing_constraints: List[str] = sorted(expected_constraints)
        missing_indexes: List[str] = sorted(expected_indexes)
        not_online: List[str] = []

        while True:
            with self.driver.session() as session:
                state = self._fetch_schema_state(session)
            if state is None:
                return {
                    "ok": False,
                    "error": "无法读取 Neo4j Schema（SHOW CONSTRAINTS / SHOW INDEXES 失败）",
                    "missing_constraints": sorted(expected_constraints),
                    "missing_indexes": sorted(expected_indexes),
                    "not_online": [],
                    "constraint_count": 0,
                    "index_count": 0,
                }
            existing_constraints, index_states = state
            missing_constraints = sorted(expected_constraints - existing_constraints)
            missing_indexes = sorted(expected_indexes - set(index_states))
            not_online = sorted(
                name for name in expected_indexes
                if name in index_states and index_states[name] != "ONLINE"
            )
            if not missing_constraints and not missing_indexes and not not_online:
                break
            if time.time() >= deadline:
                break
            time.sleep(1.0)

        ok = not missing_constraints and not missing_indexes and not not_online
        result = {
            "ok": ok,
            "missing_constraints": missing_constraints,
            "missing_indexes": missing_indexes,
            "not_online": not_online,
            "expected_constraints": len(expected_constraints),
            "expected_indexes": len(expected_indexes),
            "constraint_count": len(existing_constraints),
            "index_count": len(index_states),
        }
        if ok:
            logger.info(
                "Schema 校验通过：唯一约束 %d/%d，普通索引 %d/%d（全部 ONLINE）",
                len(expected_constraints), len(expected_constraints),
                len(expected_indexes), len(expected_indexes),
            )
        else:
            logger.error(
                "Schema 校验失败：缺失约束 %s；缺失索引 %s；未就绪索引 %s",
                missing_constraints, missing_indexes, not_online,
            )
        return result

    # ------------------------------------------------------------------
    # 删除（仅限契约内名称，供开发/重建使用）
    # ------------------------------------------------------------------
    def drop_schema(self) -> Dict[str, Any]:
        """删除契约内的约束与索引（仅开发/测试重建用，不影响业务节点数据）。"""
        dropped: List[str] = []
        failed: List[Dict[str, str]] = []
        with self.driver.session() as session:
            for name in expected_constraint_names():
                stmt = f"DROP CONSTRAINT {name} IF EXISTS"
                try:
                    session.run(stmt).consume()
                    dropped.append(stmt)
                except Neo4jError as exc:
                    failed.append({"statement": stmt, "error": str(exc)})
            for name in expected_index_names():
                stmt = f"DROP INDEX {name} IF EXISTS"
                try:
                    session.run(stmt).consume()
                    dropped.append(stmt)
                except Neo4jError as exc:
                    failed.append({"statement": stmt, "error": str(exc)})
        return {"dropped": dropped, "failed": failed}


def _print_summary(action: str, init_result: Optional[Dict[str, Any]], validation: Dict[str, Any]) -> None:
    print("\n" + "=" * 60)
    print("Neo4j Schema 管理结果")
    print("=" * 60)
    if init_result is not None:
        print(f"初始化语句：共 {init_result['total']} 条，"
              f"成功 {len(init_result['executed'])} 条，失败 {len(init_result['failed'])} 条")
        for item in init_result["failed"]:
            print(f"  - 失败语句：{item['statement']}")
            print(f"    错误：{item['error']}")
    print(f"校验结果：{'PASS' if validation.get('ok') else 'FAIL'}")
    print(f"  期望约束：{validation.get('expected_constraints', 0)} 条，"
          f"缺失：{validation.get('missing_constraints') or '无'}")
    print(f"  期望索引：{validation.get('expected_indexes', 0)} 条，"
          f"缺失：{validation.get('missing_indexes') or '无'}")
    if validation.get("not_online"):
        print(f"  未就绪索引：{validation['not_online']}")
    print(f"  Neo4j 当前约束总数 {validation.get('constraint_count', 0)}，"
          f"索引总数 {validation.get('index_count', 0)}")
    print(f"契约规模：{len(NodeType)} 种节点，{len(RELATION_SCHEMAS)} 种关系，"
          f"{len(NODE_SCHEMAS)} 项节点属性契约")
    print(f"动作：{action}")
    print("=" * 60)


def main(argv: Optional[List[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(description="智慧问诊Agent系统 - Neo4j Schema 管理")
    parser.add_argument(
        "action", nargs="?", default="init", choices=["init", "check", "drop"],
        help="init=初始化并校验（默认）；check=仅校验；drop=删除契约内约束与索引",
    )
    args = parser.parse_args(argv)

    manager = SchemaManager()
    try:
        manager.driver.verify_connectivity()
    except (ServiceUnavailable, Neo4jError, Exception) as exc:  # noqa: BLE001
        print(f"[FAIL] 无法连接 Neo4j（{settings.neo4j_uri}）：{exc}")
        print("修复建议：docker-compose up -d neo4j，并检查 .env 的 NEO4J_* 配置")
        manager.close()
        return 1

    try:
        init_result = None
        if args.action == "init":
            init_result = manager.initialize_schema()
        elif args.action == "drop":
            drop_result = manager.drop_schema()
            print(f"已删除 {len(drop_result['dropped'])} 条 Schema 语句，失败 {len(drop_result['failed'])} 条")
            return 0 if not drop_result["failed"] else 1

        validation = manager.validate_schema()
        _print_summary(args.action, init_result, validation)

        if init_result is not None and init_result["failed"]:
            return 1
        return 0 if validation.get("ok") else 1
    finally:
        manager.close()


if __name__ == "__main__":
    raise SystemExit(main())
