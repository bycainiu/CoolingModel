"""
日志模块 - 统一日志配置
"""
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

# Windows 终端中文输出修复
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass


def setup_logger(name: str = "graybox", level: str = "INFO") -> logging.Logger:
    """配置并返回统一 logger"""
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    log_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(log_level)

    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)s %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 控制台输出
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(log_level)
    console.setFormatter(fmt)
    logger.addHandler(console)

    # 文件输出
    log_dir = os.getenv("LOG_DIR", "./logs")
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    today = datetime.now().strftime("%Y%m%d")
    fh = logging.FileHandler(f"{log_dir}/graybox_{today}.log", encoding="utf-8")
    fh.setLevel(log_level)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger
