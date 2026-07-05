"""
训练入口脚本 - 完整训练流程
从本地 parquet 读取特征表，拟合机理基线 + 训练残差模型，保存到 model_files/
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from common.logger import setup_logger
from physics_baseline.baseline_manager import fit_all_baselines, save_baselines
from models.train.trainer import train_residual_model, save_model

logger = setup_logger("run_train")

DATA_DIR = Path(__file__).parent.parent / "data"
MODEL_DIR = Path(__file__).parent.parent / "model_files"


def main():
    DATA_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    # 读取四类特征表
    features = {}
    for name in ["chp", "cwp", "ct", "chiller"]:
        path = DATA_DIR / f"features_{name}.parquet"
        if path.exists():
            features[name] = pd.read_parquet(path)
            logger.info("加载 %s: %d 行", name, len(features[name]))
        else:
            logger.warning("特征表 %s 不存在，跳过", name)

    if not features:
        logger.error("没有可用的特征表，请先运行 run_features.py")
        return

    # 拟合机理基线
    logger.info("拟合机理基线...")
    baselines = fit_all_baselines(features)
    save_baselines(baselines, output_dir=str(MODEL_DIR / "baselines"))

    # 训练残差模型
    device_configs = {
        "chp": {"label_col": "power_chp_total"},
        "cwp": {"label_col": "power_cwp_total"},
        "ct": {"label_col": "power_ct_total"},
        "chiller": {"label_col": "power_chiller_total"},
    }

    for device_type, cfg in device_configs.items():
        df = features.get(device_type)
        if df is None or len(df) < 20:
            logger.warning("跳过 %s: 数据不足", device_type)
            continue

        bl = baselines.get(device_type)
        if bl is None:
            logger.warning("跳过 %s: 机理基线缺失", device_type)
            continue

        logger.info("=" * 40)
        logger.info("训练 %s 残差模型", device_type)

        result = train_residual_model(
            df=df,
            y_phy=bl["y_phy"],
            label_col=cfg["label_col"],
            device_type=device_type,
        )

        save_model(result, device_type, output_dir=str(MODEL_DIR))

    logger.info("所有模型训练完成")


if __name__ == "__main__":
    main()
