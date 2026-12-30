"""LangGraph 执行态持久化（checkpointer，TDD §13）。

本模块是执行态持久化的**唯一入口**，也是 ``thread_id`` 构造规则的**唯一主人**（R1）：

- ``build_thread_id(user_id, session_id)``：全项目唯一构造点，格式
  ``f"user_{user_id}__session_{session_id}"``。必须含 ``user_id``，否则用户 B 猜到
  A 的 session_id 就能读到 A 的医疗中间态；其他模块一律导入，禁止自行拼接。
- ``get_checkpointer()``：进程级单例 ``SqliteSaver``（``check_same_thread=False``，
  双检锁创建），库文件路径与开关读取 ``config.settings`` 的
  ``checkpoint_enabled`` / ``checkpoint_db_path``；开关关闭时返回 ``None``。
- ``make_run_config(thread_id, callbacks=None)``：组装 LangGraph 运行配置。
- ``begin_turn(thread_id)`` / ``end_turn(thread_id)``：轮首清空执行态、轮尾仅回收
  ``anon:`` 临时线程（用户线程保留供排障/回溯）。
- ``prune_threads(prefix)``：按前缀回收线程；只使用 ``saver.list()`` +
  ``saver.delete_thread()`` 公开 API，禁止写死表名（版本升级会静默失效）。
- ``get_thread_state`` / ``get_thread_history`` / ``describe_thread``：可观测面。

降级原则：``begin_turn`` / ``end_turn`` / ``prune_threads`` / 检视函数全部
``try/except`` + ``logger.warning``，执行态清理失败绝不能让问诊报错。

用法::

    python src/agents/checkpointer.py   # 零 LLM 自测（失败退出码非 0）
"""

from __future__ import annotations

import operator
import sqlite3
import sys
import tempfile
import threading
from pathlib import Path
from typing import Annotated, Any, Dict, Iterator, List, Optional, TypedDict

# 让 ``python src/agents/checkpointer.py`` 从任意工作目录都能 import 项目包
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langgraph.checkpoint.sqlite import SqliteSaver  # noqa: E402
from langgraph.graph import END, START, StateGraph  # noqa: E402

from config.paths import PROJECT_ROOT as _CONFIG_PROJECT_ROOT  # noqa: E402
from config.settings import settings  # noqa: E402
from src.common.logger import setup_logger  # noqa: E402

logger = setup_logger("agents.checkpointer", "agents.log")

# 进程级单例（双检锁）
_checkpointer: Optional[SqliteSaver] = None
_checkpointer_lock = threading.Lock()

# 匿名线程前缀（run() 无用户上下文时自动生成，轮尾回收）
ANON_THREAD_PREFIX = "anon:"


# ===========================================================================
# thread_id 契约（R1：唯一构造点）
# ===========================================================================
def build_thread_id(user_id: Any, session_id: Any) -> str:
    """构造带用户归属的 thread_id（全项目唯一构造点）。

    Args:
        user_id: 认证后的用户 ID（取自 JWT 解析的 ``User.id``，前端不可伪造）。
        session_id: 会话 ID。

    Returns:
        ``f"user_{user_id}__session_{session_id}"``。

    Raises:
        ValueError: ``user_id`` 或 ``session_id`` 为空。
    """
    uid = "" if user_id is None else str(user_id)
    sid = "" if session_id is None else str(session_id)
    if not uid.strip():
        raise ValueError("build_thread_id 需要非空的 user_id（防止跨用户读到医疗中间态）")
    if not sid.strip():
        raise ValueError("build_thread_id 需要非空的 session_id")
    return f"user_{uid}__session_{sid}"


def make_run_config(
    thread_id: str,
    callbacks: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """组装 LangGraph 运行配置： ``{"configurable": {"thread_id": ...}}``。

    Args:
        thread_id: ``build_thread_id()`` 或 ``anon:<uuid>`` 生成的线程 ID。
        callbacks: 可选的 LangChain callbacks 列表（tracing 用）。

    Raises:
        ValueError: ``thread_id`` 为空。
    """
    if not thread_id:
        raise ValueError("make_run_config 需要非空的 thread_id")
    config: Dict[str, Any] = {"configurable": {"thread_id": str(thread_id)}}
    if callbacks is not None:
        config["callbacks"] = callbacks
    return config


# ===========================================================================
# SqliteSaver 单例
# ===========================================================================
def _resolve_db_path() -> Path:
    """解析 checkpoint 库路径：相对路径按项目根目录解析。"""
    raw = Path(str(settings.checkpoint_db_path))
    if not raw.is_absolute():
        raw = _CONFIG_PROJECT_ROOT / raw
    return raw


def get_checkpointer() -> Optional[SqliteSaver]:
    """获取进程级单例 SqliteSaver；``checkpoint_enabled=False`` 时返回 ``None``。

    SQLite 连接以 ``check_same_thread=False`` 打开（API 层经线程池调用，全进程共用
    一个 saver；``SqliteSaver`` 内部自带锁串行化游标）。首次创建时显式调用
    ``setup()`` 建表并开启 WAL。
    """
    if not settings.checkpoint_enabled:
        return None

    global _checkpointer
    if _checkpointer is None:
        with _checkpointer_lock:
            if _checkpointer is None:
                db_path = _resolve_db_path()
                db_path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(str(db_path), check_same_thread=False)
                try:
                    saver = SqliteSaver(conn)
                    saver.setup()
                except Exception:
                    conn.close()
                    raise
                _checkpointer = saver
                logger.info("LangGraph checkpointer 就绪：%s", db_path)
    return _checkpointer


def reset_checkpointer() -> None:
    """关闭并丢弃进程级单例（测试/重配路径用）。"""
    global _checkpointer
    with _checkpointer_lock:
        if _checkpointer is not None:
            try:
                _checkpointer.conn.close()
            except Exception as exc:  # noqa: BLE001
                logger.warning("关闭 checkpointer 连接失败：%s", exc)
            _checkpointer = None


# ===========================================================================
# 轮次生命周期（全部降级不阻断主链路）
# ===========================================================================
def begin_turn(thread_id: str) -> None:
    """轮首清空该线程的执行态，避免累加字段跨轮翻倍（TDD §13.3）。"""
    if not thread_id:
        return
    try:
        saver = get_checkpointer()
        if saver is not None:
            saver.delete_thread(str(thread_id))
    except Exception as exc:  # noqa: BLE001
        logger.warning("begin_turn 清理执行态失败（thread_id=%s）：%s", thread_id, exc)


def end_turn(thread_id: str) -> None:
    """轮尾回收临时线程：仅删除 ``anon:`` 线程，用户线程保留（供排障/回溯）。"""
    if not thread_id:
        return
    if not str(thread_id).startswith(ANON_THREAD_PREFIX):
        return
    try:
        saver = get_checkpointer()
        if saver is not None:
            saver.delete_thread(str(thread_id))
    except Exception as exc:  # noqa: BLE001
        logger.warning("end_turn 回收临时线程失败（thread_id=%s）：%s", thread_id, exc)


def prune_threads(prefix: str) -> int:
    """删除所有以 ``prefix`` 开头的线程，返回删除的线程数。

    只使用公开 API：``saver.list(None)`` 枚举 + ``saver.delete_thread()`` 删除，
    禁止写死表名（版本升级会静默失效）。失败时记录 warning 并返回 0。
    """
    if not prefix:
        return 0
    try:
        saver = get_checkpointer()
        if saver is None:
            return 0
        matched = set()
        for tup in saver.list(None):
            try:
                tid = tup.config["configurable"]["thread_id"]
            except (KeyError, TypeError):
                continue
            if str(tid).startswith(prefix):
                matched.add(str(tid))
        for tid in matched:
            saver.delete_thread(tid)
        if matched:
            logger.info("prune_threads 清理 %d 个线程（prefix=%s）", len(matched), prefix)
        return len(matched)
    except Exception as exc:  # noqa: BLE001
        logger.warning("prune_threads 清理失败（prefix=%s）：%s", prefix, exc)
        return 0


# ===========================================================================
# 可观测面（检视函数，失败降级）
# ===========================================================================
def get_thread_state(thread_id: str) -> Optional[Dict[str, Any]]:
    """回读该线程最新持久化快照的 state 字段（无则返回 ``None``）。"""
    if not thread_id:
        return None
    try:
        saver = get_checkpointer()
        if saver is None:
            return None
        tup = saver.get_tuple(make_run_config(thread_id))
        if tup is None:
            return None
        checkpoint = tup.checkpoint or {}
        values = checkpoint.get("channel_values") if isinstance(checkpoint, dict) else None
        return dict(values) if isinstance(values, dict) else {}
    except Exception as exc:  # noqa: BLE001
        logger.warning("get_thread_state 读取失败（thread_id=%s）：%s", thread_id, exc)
        return None


def get_thread_history(thread_id: str, limit: int = 50) -> List[Dict[str, Any]]:
    """返回该线程轮内检查点列表（已完成节点 / intent / symptoms / 消息步数）。"""
    if not thread_id:
        return []
    try:
        saver = get_checkpointer()
        if saver is None:
            return []
        entries: List[Dict[str, Any]] = []
        for tup in saver.list(make_run_config(thread_id), limit=limit):
            checkpoint = tup.checkpoint or {}
            values = checkpoint.get("channel_values") if isinstance(checkpoint, dict) else {}
            values = values if isinstance(values, dict) else {}
            metadata = tup.metadata if isinstance(tup.metadata, dict) else {}
            entries.append(
                {
                    "checkpoint_id": (tup.config.get("configurable") or {}).get("checkpoint_id"),
                    "step": metadata.get("step"),
                    "source": metadata.get("source"),
                    "intent": values.get("intent", ""),
                    "symptoms": list(values.get("symptoms") or []),
                    "messages_count": len(values.get("messages") or []),
                }
            )
        return entries
    except Exception as exc:  # noqa: BLE001
        logger.warning("get_thread_history 读取失败（thread_id=%s）：%s", thread_id, exc)
        return []


def describe_thread(thread_id: str) -> str:
    """返回 ``hit|empty @ <db path>``（供日志观测）。"""
    db_path = _resolve_db_path()
    if not thread_id:
        return f"empty @ {db_path}"
    try:
        saver = get_checkpointer()
        if saver is None:
            return f"empty @ {db_path} (disabled)"
        exists = saver.get_tuple(make_run_config(thread_id)) is not None
        return f"{'hit' if exists else 'empty'} @ {db_path}"
    except Exception as exc:  # noqa: BLE001
        logger.warning("describe_thread 失败（thread_id=%s）：%s", thread_id, exc)
        return f"error @ {db_path}"


# ===========================================================================
# 模块自测（零 LLM：契约 / 落盘重开 / 翻倍事故复现 / 单例与路径）
# ===========================================================================
def _iter_thread_ids(saver: Any) -> Iterator[str]:
    """通过公开 API 枚举当前库中所有 thread_id。"""
    seen = set()
    for tup in saver.list(None):
        try:
            tid = tup.config["configurable"]["thread_id"]
        except (KeyError, TypeError):
            continue
        tid = str(tid)
        if tid not in seen:
            seen.add(tid)
            yield tid


class _MiniState(TypedDict, total=False):
    query: str
    symptoms: Annotated[list, operator.add]
    disclaimers: Annotated[list, operator.add]


def _mini_node(state: _MiniState) -> dict:
    return {"symptoms": ["头痛"], "disclaimers": ["仅供健康参考，不替代面诊"]}


def _build_mini_graph(saver: Any):
    """构建最小累加图（零 LLM），用于复现/验证累加字段翻倍事故。"""
    workflow = StateGraph(_MiniState)
    workflow.add_node("mini", _mini_node)
    workflow.add_edge(START, "mini")
    workflow.add_edge("mini", END)
    return workflow.compile(checkpointer=saver)


def _self_test() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass

    print("=" * 70)
    print("checkpointer 模块自测（零 LLM）")
    print("=" * 70)

    errors: List[str] = []
    passed: List[str] = []

    def check(cond: bool, name: str, detail: str = "") -> None:
        if cond:
            passed.append(name)
            print(f"  [OK] {name}")
        else:
            msg = f"{name}{('：' + detail) if detail else ''}"
            errors.append(msg)
            print(f"  [FAIL] {msg}")

    # ---- [1] thread_id 契约与用户隔离 ----
    print("\n[1] thread_id 契约与用户隔离")
    tid_a = build_thread_id(1001, "sess-abc")
    check(tid_a == "user_1001__session_sess-abc", "ThreadIdFormat", f"实际 {tid_a!r}")
    check("1001" in tid_a, "ThreadIdContainsUserId")
    tid_b = build_thread_id(1002, "sess-abc")
    check(tid_a != tid_b, "UserIsolation", "不同 user_id 同 session_id 必须产生不同 thread_id")
    for bad_args in (("", "s"), ("u", ""), (None, "s"), ("u", None)):
        try:
            build_thread_id(*bad_args)
            errors.append(f"build_thread_id{bad_args} 应抛 ValueError")
            print(f"  [FAIL] build_thread_id{bad_args} 应抛 ValueError")
        except ValueError:
            pass
    check(True, "ThreadIdRejectsEmpty")
    cfg = make_run_config(tid_a, callbacks=["cb"])
    check(
        cfg.get("configurable", {}).get("thread_id") == tid_a and cfg.get("callbacks") == ["cb"],
        "RunConfigContract",
        f"实际 {cfg!r}",
    )
    check("callbacks" not in make_run_config(tid_a), "RunConfigNoCallbacksKey")

    # ---- 临时库，避免污染默认 data/checkpoints ----
    old_enabled = settings.checkpoint_enabled
    old_path = settings.checkpoint_db_path
    tmp_dir = tempfile.TemporaryDirectory()
    tmp_path = Path(tmp_dir.name) / "agent_checkpoints.sqlite"
    try:
        settings.checkpoint_enabled = True
        settings.checkpoint_db_path = str(tmp_path)
        reset_checkpointer()

        # ---- [4] 单例与配置路径契约 ----
        print("\n[2] 单例与配置路径契约")
        saver = get_checkpointer()
        check(saver is not None, "SingletonNotNull")
        check(get_checkpointer() is saver, "SingletonSameInstance")
        check(tmp_path.exists(), "DbFileCreatedAtConfiguredPath", str(tmp_path))
        settings.checkpoint_enabled = False
        check(get_checkpointer() is None, "DisabledReturnsNone")
        settings.checkpoint_enabled = True
        check(get_checkpointer() is saver, "ReenabledReturnsSameSingleton")
        from config.settings import Settings

        default_path = Settings.model_fields["checkpoint_db_path"].default
        default_enabled = Settings.model_fields["checkpoint_enabled"].default
        check(
            default_path == "data/checkpoints/agent_checkpoints.sqlite" and default_enabled is True,
            "SettingsDefaults",
            f"enabled={default_enabled!r}, path={default_path!r}",
        )
        settings.checkpoint_db_path = str(tmp_path)

        # ---- [2] 落盘后重开连接仍可读（重启不丢） ----
        print("\n[3] 落盘后重开连接仍可读")
        saver = get_checkpointer()
        mini = _build_mini_graph(saver)
        persist_tid = build_thread_id(7, "persist")
        mini.invoke({"query": "q"}, config=make_run_config(persist_tid))
        reset_checkpointer()
        saver = get_checkpointer()
        reopened_state = get_thread_state(persist_tid)
        check(
            reopened_state is not None and reopened_state.get("symptoms") == ["头痛"],
            "PersistedAcrossReopen",
            f"回读 {reopened_state!r}",
        )
        check(
            describe_thread(persist_tid).startswith("hit @"),
            "DescribeThreadHit",
            describe_thread(persist_tid),
        )
        history = get_thread_history(persist_tid)
        check(bool(history), "ThreadHistoryNonEmpty")

        # ---- [3] 累加事故复现与 begin_turn 修复 ----
        print("\n[4] 累加事故复现与 begin_turn 修复")
        mini = _build_mini_graph(saver)
        turn_tid = build_thread_id(8, "turn")
        mini.invoke({"query": "q1"}, config=make_run_config(turn_tid))
        mini.invoke({"query": "q2"}, config=make_run_config(turn_tid))
        doubled = get_thread_state(turn_tid) or {}
        check(
            len(doubled.get("symptoms") or []) >= 2,
            "DoublingIncidentReproduced",
            f"同一 thread 二次 invoke 应翻倍，实际 {doubled.get('symptoms')!r}",
        )
        begin_turn(turn_tid)
        check(get_thread_state(turn_tid) is None, "BeginTurnClearsThread")
        mini.invoke({"query": "q3"}, config=make_run_config(turn_tid))
        fixed = get_thread_state(turn_tid) or {}
        check(
            fixed.get("symptoms") == ["头痛"]
            and fixed.get("disclaimers") == ["仅供健康参考，不替代面诊"],
            "BeginTurnFixesAccumulation",
            f"实际 {fixed.get('symptoms')!r} / {fixed.get('disclaimers')!r}",
        )

        # ---- end_turn 仅回收 anon 线程，用户线程保留 ----
        print("\n[5] end_turn 与 prune_threads")
        end_turn(turn_tid)
        check(get_thread_state(turn_tid) is not None, "EndTurnKeepsUserThread")
        anon_tid = f"{ANON_THREAD_PREFIX}selftest-endturn"
        mini.invoke({"query": "q"}, config=make_run_config(anon_tid))
        end_turn(anon_tid)
        check(get_thread_state(anon_tid) is None, "EndTurnDeletesAnonThread")

        for suffix in ("prune1", "prune2"):
            mini.invoke(
                {"query": "q"},
                config=make_run_config(f"{ANON_THREAD_PREFIX}selftest-{suffix}"),
            )
        removed = prune_threads(f"{ANON_THREAD_PREFIX}selftest-")
        remaining = set(_iter_thread_ids(saver))
        check(
            removed == 2 and not any(t.startswith(f"{ANON_THREAD_PREFIX}selftest-") for t in remaining),
            "PruneThreadsByPrefix",
            f"removed={removed}, remaining={sorted(remaining)}",
        )

        # ---- 降级：清理异常不得抛出 ----
        print("\n[6] 降级：清理失败不阻断主链路")
        from unittest import mock

        # 直接脚本运行（__name__ == "__main__"）与包导入是两份模块对象，
        # 必须 patch 当前模块自身的 get_checkpointer，才能命中函数内的全局名字。
        this_module = sys.modules[__name__]

        with mock.patch.object(this_module, "get_checkpointer", side_effect=RuntimeError("boom")):
            try:
                begin_turn(turn_tid)
                end_turn(anon_tid)
                removed_on_error = prune_threads(ANON_THREAD_PREFIX)
                state_on_error = get_thread_state(turn_tid)
                history_on_error = get_thread_history(turn_tid)
                desc_on_error = describe_thread(turn_tid)
                degraded_ok = (
                    removed_on_error == 0
                    and state_on_error is None
                    and history_on_error == []
                    and desc_on_error.startswith("error @")
                )
            except Exception as exc:  # noqa: BLE001
                degraded_ok = False
                detail = repr(exc)
            else:
                detail = (
                    f"removed={removed_on_error!r}, state={state_on_error!r}, "
                    f"history={history_on_error!r}, desc={desc_on_error!r}"
                )
            check(degraded_ok, "DegradeNeverRaises", detail)

    finally:
        reset_checkpointer()
        settings.checkpoint_enabled = old_enabled
        settings.checkpoint_db_path = old_path
        try:
            tmp_dir.cleanup()
        except Exception:  # noqa: BLE001
            pass

    print("\n" + "=" * 70)
    if errors:
        print(f"[FAIL] checkpointer 自测失败（{len(errors)}/{len(errors) + len(passed)} 项）：")
        for err in errors:
            print(f"  - {err}")
        print("=" * 70)
        return 1
    print(f"[OK] checkpointer 自测全绿（{len(passed)} 项断言通过）")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_test())
