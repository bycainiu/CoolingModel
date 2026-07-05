"""
特征表生成入口脚本
从本地 DWD parquet 读取，生成四类特征表并保存为本地 parquet
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from common.logger import setup_logger
from features.generate_all import generate_all_features

logger = setup_logger("run_features")

DATA_DIR = Path(__file__).parent.parent / "data"
FEATURE_TABLE_MAP = {
    "chp": "features_chp",
    "cwp": "features_cwp",
    "ct": "features_ct",
    "chiller": "features_chiller",
}


def main():
    DATA_DIR.mkdir(exist_ok=True)

    # 读取 DWD
    dwd_path = DATA_DIR / "dwd_point_data.parquet"
    if not dwd_path.exists():
        logger.error("DWD 缓存不存在，请先运行 run_dwd.py")
        return {}

    logger.info("读取 DWD 本地缓存...")
    df_dwd = pd.read_parquet(dwd_path)
    logger.info("DWD 表: %d 行, %d 列", len(df_dwd), len(df_dwd.columns))

    # 生成四类特征表
    results = generate_all_features(df_dwd)

    # 保存为本地 parquet
    for device_type, table_name in FEATURE_TABLE_MAP.items():
        feat_df = results.get(device_type)
        if feat_df is not None and not feat_df.empty:
            path = DATA_DIR / f"{table_name}.parquet"
            feat_df.to_parquet(path, index=False)
            logger.info("保存 %s: %d 行 -> %s", table_name, len(feat_df), path)
        else:
            logger.warning("跳过 %s: 数据为空", table_name)

    return results


if __name__ == "__main__":
    main()
