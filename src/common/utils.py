"""通用工具函数模块。

- clean_text: 去除多余空格和特殊字符
- retry_on_error: 错误重试装饰器
- timer: 函数计时装饰器
"""

import functools
import logging
import re
import time
from typing import Callable, Tuple, Type, TypeVar

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable)

# 控制字符（含 C0 / DEL / C1 控制字符）
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
# 空白字符（含全角空格）
_WHITESPACE_RE = re.compile(r"\s+")
# 允许保留的字符：中文、字母数字、下划线、空白，以及常见中英文标点
_ALLOWED_CHARS_RE = re.compile(
    r"[^\w\u4e00-\u9fff\s，。！？；：、（）()《》【】“”‘’\"'—\-.,!?;:%/+]"
)


def clean_text(text: str) -> str:
    """清洗文本：去除多余空格、控制字符与特殊字符。

    保留中文、字母数字、常见中英文标点，将连续空白折叠为单个空格。

    Args:
        text: 原始文本。

    Returns:
        清洗后的文本；输入为空或 None 时返回空字符串。
    """
    if not text:
        return ""

    text = str(text)
    text = _CONTROL_CHARS_RE.sub(" ", text)
    text = _ALLOWED_CHARS_RE.sub("", text)
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def retry_on_error(
    max_retries: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: Tuple[Type[BaseException], ...] = (Exception,),
) -> Callable[[F], F]:
    """错误重试装饰器。

    被装饰函数抛出指定异常时自动重试，最多重试 ``max_retries`` 次（不含首次调用），
    重试间隔按 ``delay * backoff ** n`` 递增。

    Args:
        max_retries: 最大重试次数，默认 3。
        delay: 首次重试等待秒数，默认 1.0。
        backoff: 退避倍数，默认 2.0（设为 1.0 则固定间隔）。
        exceptions: 需要重试的异常类型，默认捕获所有 Exception。

    Example:
        >>> @retry_on_error(max_retries=3)
        ... def fetch():
        ...     ...
    """

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            wait = delay
            last_exc = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:
                    last_exc = exc
                    if attempt >= max_retries:
                        break
                    logger.warning(
                        "%s 第 %d/%d 次调用失败：%s，%.1fs 后重试",
                        func.__name__,
                        attempt + 1,
                        max_retries,
                        exc,
                        wait,
                    )
                    time.sleep(wait)
                    wait *= backoff
            logger.error("%s 重试 %d 次后仍失败：%s", func.__name__, max_retries, last_exc)
            raise last_exc

        return wrapper  # type: ignore[return-value]

    return decorator


def timer(func: F) -> F:
    """函数计时装饰器，记录函数执行耗时并返回原结果。"""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start
            logger.info("%s 执行耗时 %.4fs", func.__name__, elapsed)

    return wrapper  # type: ignore[return-value]


__all__ = ["clean_text", "retry_on_error", "timer"]
