"""可观测与 Tracing 钩子（TDD §11；离线评估与线上 API 共用）。

后端选择（每次调用时读取环境变量，便于测试与运行时切换）：

1. 设置 ``LANGFUSE_PUBLIC_KEY`` + ``LANGFUSE_SECRET_KEY`` → **Langfuse**（自托管/
   医疗合规数据不出域优先；``get_callbacks()`` 返回 Langfuse ``CallbackHandler``
   补全 LangGraph 内层 LLM 调用树）；
2. 否则 ``LANGSMITH_TRACING`` 为真 → **LangSmith**（LangChain 读取 env 自动 trace，
   ``get_callbacks()`` 返回空列表；trace 含节点 → LLM → ``tool_calls`` 完整调用树）；
3. 否则 **no-op**（零开销，不导入任何 SDK）。

契约：
- ``trace_span(name, **meta)``：请求/用例级业务 span 上下文管理器，句柄提供
  ``update(**kwargs)``；元数据携带 request_id / session_id / user_id / query →
  intent / duration_ms / ok / tool_calls；
- ``get_callbacks()``：返回透传给 ``graph.run(callbacks=...)`` 的回调列表；
- ``flush_observability()``：进程退出/评估结束时刷出缓冲（失败静默）；
- 所有后端调用 try/except 包裹——**绝不因可观测失败打断请求/评估**（降级记
  ``logs/observe.log``）。

用法::

    from src.common.observe import get_callbacks, trace_span, flush_observability

    with trace_span("consult", query=query, user_id=uid) as span:
        state = graph.run(query, callbacks=get_callbacks(), thread_id=tid)
        span.update(intent=state.get("intent"), tool_calls=extract_tool_calls(state))
    flush_observability()
"""

from __future__ import annotations

import os
import re
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

# 让直接执行/导入时都能找到项目包
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# pydantic-settings 只把 .env 注入 Settings 对象；observe / SDK 经 os.getenv 读 env，
# 必须先把 .env 加载进 os.environ（TDD §11 工程红线 2）。
try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
except Exception:  # noqa: BLE001
    pass

from src.common.logger import setup_logger  # noqa: E402

logger = setup_logger("common.observe", "observe.log")

_TRUTHY = {"1", "true", "yes", "on"}
_ENV_ALIAS_LOCK = threading.Lock()
_LANGFUSE_CLIENT: Any = None
_LANGFUSE_LOCK = threading.Lock()
_LANGFUSE_CALLBACKS: Optional[List[Any]] = None
_ENV_ALIASES_READY = False


# ===========================================================================
# 后端识别
# ===========================================================================
def _env(name: str) -> str:
    return (os.getenv(name) or "").strip()


def _is_truthy(value: str) -> bool:
    return value.strip().lower() in _TRUTHY


def detect_backend() -> str:
    """返回当前可观测后端：``"langfuse"`` / ``"langsmith"`` / ``"noop"``。"""
    if _env("LANGFUSE_PUBLIC_KEY") and _env("LANGFUSE_SECRET_KEY"):
        return "langfuse"
    if _is_truthy(_env("LANGSMITH_TRACING")):
        return "langsmith"
    return "noop"


def _ensure_langsmith_env() -> None:
    """补齐 LangChain 旧版 env 别名（不覆盖用户已显式配置的值）。"""
    global _ENV_ALIASES_READY
    if _ENV_ALIASES_READY:
        return
    with _ENV_ALIAS_LOCK:
        if _ENV_ALIASES_READY:
            return
        try:
            if not _env("LANGCHAIN_TRACING_V2"):
                os.environ["LANGCHAIN_TRACING_V2"] = "true"
            pairs = (
                ("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"),
                ("LANGSMITH_PROJECT", "LANGCHAIN_PROJECT"),
                ("LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT"),
            )
            for src, dst in pairs:
                value = _env(src)
                if value and not _env(dst):
                    os.environ[dst] = value
        except Exception as exc:  # noqa: BLE001
            logger.warning("补全 LangSmith 环境变量失败（忽略）：%s", exc)
        _ENV_ALIASES_READY = True


def _get_langfuse_client() -> Any:
    """懒创建 Langfuse 进程级客户端（失败返回 None）。"""
    global _LANGFUSE_CLIENT
    if _LANGFUSE_CLIENT is not None:
        return _LANGFUSE_CLIENT
    with _LANGFUSE_LOCK:
        if _LANGFUSE_CLIENT is None:
            from langfuse import Langfuse  # 未安装时抛 ImportError，由调用方降级

            kwargs: Dict[str, Any] = {
                "public_key": _env("LANGFUSE_PUBLIC_KEY"),
                "secret_key": _env("LANGFUSE_SECRET_KEY"),
            }
            host = _env("LANGFUSE_HOST")
            if host:
                kwargs["host"] = host
            _LANGFUSE_CLIENT = Langfuse(**kwargs)
    return _LANGFUSE_CLIENT


# ===========================================================================
# Span 句柄与业务 span
# ===========================================================================
class SpanHandle:
    """业务 span 句柄：``update(**kwargs)`` 合并元数据/输出，失败静默。"""

    def __init__(self, backend: str = "noop", raw: Any = None, metadata: Optional[Dict[str, Any]] = None):
        self.backend = backend
        self.raw = raw
        self.metadata: Dict[str, Any] = dict(metadata or {})
        self.outputs: Dict[str, Any] = {}
        self.error: Optional[BaseException] = None

    def update(self, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            self.metadata[key] = value
        try:
            if self.backend == "langsmith" and self.raw is not None:
                meta = getattr(self.raw, "metadata", None)
                if isinstance(meta, dict):
                    meta.update(kwargs)
            elif self.backend == "langfuse" and self.raw is not None:
                try:
                    self.raw.update(metadata=dict(self.metadata), output=dict(self.metadata))
                except TypeError:
                    try:
                        self.raw.update(metadata=dict(self.metadata))
                    except Exception:  # noqa: BLE001
                        pass
        except Exception as exc:  # noqa: BLE001
            logger.warning("span.update 失败（忽略）：%s", exc)


class _NoopBackend:
    """no-op 后端上下文，零开销。"""

    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False


@contextmanager
def trace_span(name: str, **meta: Any) -> Iterator[SpanHandle]:
    """请求/用例级业务 span 上下文管理器（任何后端异常都不外抛）。"""
    backend = detect_backend()
    start = time.perf_counter()
    handle = SpanHandle(backend, metadata=dict(meta))
    cm: Any = _NoopBackend()
    try:
        if backend == "langsmith":
            _ensure_langsmith_env()
            from langsmith import trace as ls_trace

            safe_meta = {k: v for k, v in meta.items() if isinstance(v, (str, int, float, bool))}
            cm = ls_trace(
                name,
                run_type="chain",
                inputs={"query": meta.get("query", "")} if "query" in meta else dict(meta),
                metadata=safe_meta,
            )
            handle.raw = cm.__enter__()
        elif backend == "langfuse":
            client = _get_langfuse_client()
            safe_meta = {k: v for k, v in meta.items() if isinstance(v, (str, int, float, bool))}
            for method_name in ("start_as_current_span", "start_span"):
                method = getattr(client, method_name, None)
                if callable(method):
                    try:
                        cm = method(name=name, metadata=safe_meta)
                    except TypeError:
                        cm = method(name)
                    break
            handle.raw = cm.__enter__()
    except Exception as exc:  # noqa: BLE001
        logger.warning("trace_span(%s) 初始化失败，降级 no-op：%s", name, exc)
        backend = "noop"
        handle = SpanHandle("noop", metadata=dict(meta))
        cm = _NoopBackend()

    if backend == "noop" or handle.raw is None:
        handle.backend = "noop"

    try:
        yield handle
    except BaseException as exc:  # noqa: BLE001
        handle.error = exc
        handle.update(ok=False, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        handle.update(duration_ms=duration_ms)
        if "ok" not in handle.metadata:
            handle.update(ok=handle.error is None)
        try:
            if handle.backend == "langsmith" and handle.raw is not None:
                outputs = {k: v for k, v in handle.metadata.items()}
                try:
                    handle.raw.end(
                        outputs=outputs,
                        error=str(handle.error) if handle.error is not None else None,
                    )
                except TypeError:
                    handle.raw.end(outputs=outputs)
                cm.__exit__(type(handle.error), handle.error, handle.error.__traceback__ if handle.error else None)
            elif handle.backend == "langfuse" and handle.raw is not None:
                try:
                    handle.raw.update(
                        metadata={k: v for k, v in handle.metadata.items() if isinstance(v, (str, int, float, bool))},
                        output={k: v for k, v in handle.metadata.items() if isinstance(v, (str, int, float, bool))},
                    )
                except Exception:  # noqa: BLE001
                    pass
                cm.__exit__(type(handle.error), handle.error, handle.error.__traceback__ if handle.error else None)
        except Exception as exc:  # noqa: BLE001
            logger.warning("trace_span(%s) 收尾失败（忽略）：%s", name, exc)


# ===========================================================================
# LangChain callbacks
# ===========================================================================
def get_callbacks() -> List[Any]:
    """返回透传给 graph.run/stream 的 LangChain callbacks 列表。

    - Langfuse 模式：返回 Langfuse ``CallbackHandler``（补内层 LLM 调用树）；
    - LangSmith / no-op 模式：返回空列表（LangSmith 由 langchain env 自动 trace）。
    """
    global _LANGFUSE_CALLBACKS
    backend = detect_backend()
    if backend == "langsmith":
        _ensure_langsmith_env()
        return []
    if backend != "langfuse":
        return []
    if _LANGFUSE_CALLBACKS is not None:
        return list(_LANGFUSE_CALLBACKS)
    try:
        _get_langfuse_client()
        handler_cls = None
        try:
            from langfuse.langchain import CallbackHandler as handler_cls  # 新版路径
        except Exception:  # noqa: BLE001
            from langfuse.callback import CallbackHandler as handler_cls  # 旧版路径
        _LANGFUSE_CALLBACKS = [handler_cls()]
    except Exception as exc:  # noqa: BLE001
        logger.warning("创建 Langfuse CallbackHandler 失败，退回空列表：%s", exc)
        _LANGFUSE_CALLBACKS = []
    return list(_LANGFUSE_CALLBACKS)


def flush_observability() -> None:
    """刷出可观测缓冲（评估结束/进程退出时调用；失败静默）。"""
    backend = detect_backend()
    try:
        if backend == "langfuse" and _LANGFUSE_CLIENT is not None:
            flush = getattr(_LANGFUSE_CLIENT, "flush", None)
            if callable(flush):
                flush()
        elif backend == "langsmith":
            try:
                from langsmith import Client

                Client().flush()
            except Exception:  # noqa: BLE001
                pass
    except Exception as exc:  # noqa: BLE001
        logger.warning("flush_observability 失败（忽略）：%s", exc)


# ===========================================================================
# 工具轨迹提取（trace 元数据包含 tool_calls）
# ===========================================================================
_TOOL_LIST_RE = re.compile(r"调用工具\s*\[([^\]]*)\]")


def extract_tool_calls(state: Any) -> List[str]:
    """从 AgentState（或 API 响应）提取工具调用名列表（去重保序）。"""
    if not isinstance(state, dict):
        return []
    explicit = state.get("tool_calls")
    if isinstance(explicit, list) and explicit:
        names: List[str] = []
        for item in explicit:
            name = item.get("name") if isinstance(item, dict) else str(item)
            name = str(name or "").strip()
            if name and name not in names:
                names.append(name)
        if names:
            return names
    names = []
    for msg in state.get("messages") or []:
        match = _TOOL_LIST_RE.search(str(msg))
        if not match:
            continue
        for raw_name in match.group(1).split(","):
            name = raw_name.strip().strip("'\"")
            if name and name not in names:
                names.append(name)
    return names


__all__ = [
    "SpanHandle",
    "detect_backend",
    "extract_tool_calls",
    "flush_observability",
    "get_callbacks",
    "trace_span",
]
