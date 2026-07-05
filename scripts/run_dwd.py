"""
DWD 清洗流水线入口脚本
支持本地 parquet 缓存，避免重复查库和远程慢写入

用法:
  python run_dwd.py            # 有缓存直接加载，无缓存则清洗
  python run_dwd.py --force    # 强制重新清洗，忽略缓存
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from data_pipeline.ods.loader import load_point_data
from data_pipeline.dwd.cleaner import run_cleaning_pipeline
from common.logger import setup_logger

logger = setup_logger("run_dwd")

DATA_DIR = Path(__file__).parent.parent / "data"
DWD_PATH = DATA_DIR / "dwd_point_data.parquet"


def main(force: bool = False):
    DATA_DIR.mkdir(exist_ok=True)

    if not force and DWD_PATH.exists():
        logger.info("发现本地 DWD 缓存: %s", DWD_PATH)
        df_clean = pd.read_parquet(DWD_PATH)
        logger.info("加载缓存: %d 行, %d 列", len(df_clean), len(df_clean.columns))
        return df_clean

    if force and DWD_PATH.exists():
        logger.info("--force 模式，忽略已有缓存，重新清洗")

    # 加载原始数据
    df_raw = load_point_data()

    if df_raw.empty:
        logger.error("point_data 为空，退出")
        return None

    # 执行清洗
    df_clean, report = run_cleaning_pipeline(df_raw)

    # 保存到本地 parquet（避免远程慢写入）
    df_clean.to_parquet(DWD_PATH, index=False)
    logger.info("DWD 数据保存到本地: %s (%d 行)", DWD_PATH, len(df_clean))

    # 保存质量报告
    report_dir = Path(__file__).parent.parent / "reports"
    report_dir.mkdir(exist_ok=True)
    with open(report_dir / "dwd_quality_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    logger.info("数据质量报告已保存")

    return df_clean


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DWD 清洗流水线")
    parser.add_argument("--force", action="store_true", help="强制重新清洗，忽略本地缓存")
    args = parser.parse_args()
    main(force=args.force)
