"""
配置加载模块 - 支持 YAML + 环境变量
"""
import os
import re
from pathlib import Path

import yaml
from dotenv import load_dotenv

# 启动时加载 .env
_dotenv_path = Path(__file__).parent.parent / ".env"
load_dotenv(_dotenv_path)


def _resolve_env_vars(value):
    """递归解析配置中的 ${VAR:default} 格式"""
    if isinstance(value, str):
        pattern = r"\$\{([^}:]+)(?::([^}]*))?\}"

        def _replace(m):
            key = m.group(1)
            default = m.group(2) if m.group(2) is not None else ""
            return os.getenv(key, default)

        return re.sub(pattern, _replace, value)
    elif isinstance(value, dict):
        return {k: _resolve_env_vars(v) for k, v in value.items()}
    elif isinstance(value, list):
        return [_resolve_env_vars(v) for v in value]
    return value


def load_config(config_path: str = None) -> dict:
    """加载配置文件，自动解析环境变量"""
    if config_path is None:
        config_path = Path(__file__).parent.parent / "configs" / "config.yaml"

    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    return _resolve_env_vars(raw)


# 全局配置单例
_config = None


def get_config() -> dict:
    global _config
    if _config is None:
        _config = load_config()
    return _config
