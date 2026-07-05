"""
ODS 层 - 原始数据加载
原样接收 point_data，不做语义改名
"""
import pandas as pd

from common.database import read_sql
from common.logger import setup_logger

logger = setup_logger("ods")


def load_point_data(limit: int = None) -> pd.DataFrame:
    """从数据库加载 point_data 原始宽表"""
    sql = "SELECT * FROM point_data"
    if limit:
        sql += f" LIMIT {limit}"

    logger.info("加载 point_data 原始数据...")
    df = read_sql(sql)
    logger.info("加载完成: %d 行, %d 列", len(df), len(df.columns))
    return df


def load_point_data_by_timerange(start: str, end: str) -> pd.DataFrame:
    """按时间范围加载"""
    sql = "SELECT * FROM point_data WHERE time_point >= :start AND time_point <= :end"
    df = read_sql(sql, params={"start": start, "end": end})
    logger.info("加载 %s ~ %s: %d 行", start, end, len(df))
    return df
