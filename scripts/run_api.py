"""
API 服务启动脚本
"""
import sys
import platform
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import uvicorn
from common.config import get_config

if __name__ == "__main__":
    cfg = get_config()["api"]
    workers = int(cfg["workers"])
    if platform.system().lower().startswith("win") and workers > 1:
        workers = 1
    uvicorn.run(
        "apps.api.main:app",
        host=cfg["host"],
        port=int(cfg["port"]),
        workers=workers,
    )
