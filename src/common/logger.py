"""统一日志配置模块。

提供 ``setup_logger(name, log_file)``，同时输出到控制台和 ``logs/`` 目录下的日志文件。
日志级别从 ``config.settings.settings.log_level`` 读取。
"""

import logging
import sys
from pathlib import Path
from typing import Optional

from config.paths import LOGS_DIR
from config.settings import settings

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s - %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def _resolve_level(level_name: str) -> int:
    """将日志级别名称解析为 logging 级别，非法值回退 INFO。"""
    level = getattr(logging, str(level_name).upper(), None)
    if not isinstance(level, int):
        return logging.INFO
    return level


def setup_logger(name: str, log_file: Optional[str] = None) -> logging.Logger:
    """创建并配置日志记录器。

    Args:
        name: 日志记录器名称（通常为模块名）。
        log_file: 日志文件名（保存于 ``logs/`` 目录下），如 ``"crawler.log"``；
            为 None 时仅输出到控制台。也支持传入绝对路径。

    Returns:
        配置完成的 ``logging.Logger`` 实例。重复调用同一名称不会重复添加 handler。
    """
    logger = logging.getLogger(name)
    logger.setLevel(_resolve_level(settings.log_level))
    logger.propagate = False  # 避免经由 root logger 重复输出

    # 幂等：清理已有 handler，防止重复调用导致日志重复打印
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    # 控制台输出
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logger.level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件输出
    if log_file:
        log_path = Path(log_file)
        if not log_path.is_absolute():
            LOGS_DIR.mkdir(parents=True, exist_ok=True)
            log_path = LOGS_DIR / log_path
        else:
            log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(logger.level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


__all__ = ["setup_logger"]
