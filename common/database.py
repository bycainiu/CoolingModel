"""
数据库连接模块 - MySQL 读写
"""
from contextlib import contextmanager

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from common.config import get_config
from common.logger import setup_logger

logger = setup_logger("db")

_engine: Engine | None = None


def get_engine() -> Engine:
    """获取数据库引擎（惰性单例）"""
    global _engine
    if _engine is not None:
        return _engine

    cfg = get_config()["database"]
    url = (
        f"mysql+pymysql://{cfg['user']}:{cfg['password']}"
        f"@{cfg['host']}:{cfg['port']}/{cfg['database']}"
        f"?charset={cfg['charset']}"
    )
    _engine = create_engine(
        url,
        pool_size=cfg.get("pool_size", 5),
        max_overflow=cfg.get("max_overflow", 10),
        pool_recycle=3600,
        pool_pre_ping=True,
    )
    logger.info("数据库连接已建立: %s:%s/%s", cfg["host"], cfg["port"], cfg["database"])
    return _engine


def read_sql(query: str, params: dict = None) -> pd.DataFrame:
    """执行 SQL 查询返回 DataFrame"""
    engine = get_engine()
    with engine.connect() as conn:
        df = pd.read_sql(text(query), conn, params=params)
    logger.debug("查询返回 %d 行", len(df))
    return df


def execute_sql(query: str, params: dict = None) -> None:
    """执行 SQL（DDL / DML）"""
    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(text(query), params or {})
        conn.commit()
    logger.debug("SQL 执行完成")


def write_df(df: pd.DataFrame, table: str, if_exists: str = "append") -> None:
    """将 DataFrame 写入数据库表（批量写入加速）"""
    engine = get_engine()
    df.to_sql(table, engine, if_exists=if_exists, index=False, method="multi", chunksize=5000)
    logger.info("写入 %d 行到表 %s", len(df), table)


@contextmanager
def get_connection():
    """获取原始连接上下文管理器"""
    engine = get_engine()
    with engine.connect() as conn:
        yield conn
