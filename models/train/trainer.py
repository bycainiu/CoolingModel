"""
LightGBM 残差模型训练模块
统一训练四类设备的残差修正模型

训练流程:
1. 时间切分 train/val/test
2. 用机理基线预测值计算残差作为新标签
3. 训练 LightGBM 残差模型
4. 分层评估（单开/双开/低频/高频）
5. 保存模型文件与训练域配置
"""
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from common.config import get_config
from common.logger import setup_logger

logger = setup_logger("train")


def time_split(df: pd.DataFrame, ratios: tuple = (0.70, 0.15, 0.15)):
    """时间顺序切分数据集，不随机打散"""
    n = len(df)
    train_end = int(n * ratios[0])
    val_end = int(n * (ratios[0] + ratios[1]))

    train = df.iloc[:train_end].copy()
    val = df.iloc[train_end:val_end].copy()
    test = df.iloc[val_end:].copy()

    logger.info("数据集切分: train=%d, val=%d, test=%d", len(train), len(val), len(test))
    return train, val, test


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """计算评估指标"""
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # MAPE - 避免除零
    mask = np.abs(y_true) > 1e-6
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100 if mask.sum() > 0 else 0

    return {"r2": float(r2), "mae": float(mae), "rmse": float(rmse), "mape": float(mape)}


def get_feature_columns(df: pd.DataFrame, label_col: str, exclude_cols: list[str] = None) -> list[str]:
    """获取模型输入特征列名（排除标签、时间、模式编码等）"""
    default_exclude = {
        "time_point", "mode_code", "tower_mode_code",
        label_col,
    }
    if exclude_cols:
        default_exclude.update(exclude_cols)

    # 还要排除标签相关的列、残差目标列、run_flag 原始列
    label_patterns = ["power_", "vfd_power_", "cop_", "current_", "residual_target"]
    for col in df.columns:
        for pat in label_patterns:
            if pat in col:
                default_exclude.add(col)

    feature_cols = [
        c for c in df.columns
        if c not in default_exclude and df[c].dtype in [np.float64, np.float32, np.int64, np.int32, float, int]
    ]
    return feature_cols


def train_residual_model(
    df: pd.DataFrame,
    y_phy: np.ndarray,
    label_col: str,
    device_type: str,
    exclude_cols: list[str] = None,
) -> dict:
    """
    训练单个设备的残差模型

    参数:
        df: 特征表（含派生特征）
        y_phy: 机理基线预测值
        label_col: 标签列名
        device_type: 设备类别
        exclude_cols: 额外排除的列

    返回:
        dict: {model, metrics, feature_cols, training_domain}
    """
    cfg = get_config()

    # 计算残差标签
    df = df.copy()
    df["residual_target"] = df[label_col].values - y_phy

    # 获取特征列
    feature_cols = get_feature_columns(df, label_col, exclude_cols)
    logger.info("[%s] 特征数: %d", device_type, len(feature_cols))

    # 时间切分
    train, val, test = time_split(df)

    # 准备数据
    X_train = train[feature_cols].values
    y_train = train["residual_target"].values
    X_val = val[feature_cols].values
    y_val = val["residual_target"].values
    X_test = test[feature_cols].values
    y_test = test["residual_target"].values

    # 训练集真实标签
    y_true_train = train[label_col].values
    y_true_val = val[label_col].values
    y_true_test = test[label_col].values

    # 机理基线
    y_phy_train = y_phy[:len(train)]
    y_phy_val = y_phy[len(train):len(train)+len(val)]
    y_phy_test = y_phy[len(train)+len(train)+len(val):len(df)]
    # 修正索引
    y_phy_train = y_phy[:len(train)]
    y_phy_val = y_phy[len(train):len(train)+len(val)]
    y_phy_test = y_phy[len(train)+len(val):]

    # LightGBM 参数
    lgbm_cfg = cfg["lgbm"]
    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": lgbm_cfg["learning_rate"],
        "max_depth": lgbm_cfg["max_depth"],
        "num_leaves": lgbm_cfg["num_leaves"],
        "min_child_samples": lgbm_cfg["min_child_samples"],
        "subsample": lgbm_cfg["subsample"],
        "colsample_bytree": lgbm_cfg["colsample_bytree"],
        "reg_alpha": lgbm_cfg["reg_alpha"],
        "reg_lambda": lgbm_cfg["reg_lambda"],
        "verbosity": lgbm_cfg["verbosity"],
        "seed": lgbm_cfg["random_state"],
    }

    train_data = lgb.Dataset(X_train, label=y_train, feature_name=feature_cols)
    val_data = lgb.Dataset(X_val, label=y_val, feature_name=feature_cols, reference=train_data)

    callbacks = [
        lgb.early_stopping(stopping_rounds=50),
        lgb.log_evaluation(period=100),
    ]

    model = lgb.train(
        params,
        train_data,
        num_boost_round=lgbm_cfg["n_estimators"],
        valid_sets=[val_data],
        callbacks=callbacks,
    )

    # 预测残差
    res_pred_train = model.predict(X_train)
    res_pred_val = model.predict(X_val)
    res_pred_test = model.predict(X_test)

    # 最终预测 = 机理基线 + 残差修正
    y_pred_train = y_phy_train + res_pred_train
    y_pred_val = y_phy_val + res_pred_val
    y_pred_test = y_phy_test + res_pred_test

    # 评估
    metrics = {
        "train": compute_metrics(y_true_train, y_pred_train),
        "val": compute_metrics(y_true_val, y_pred_val),
        "test": compute_metrics(y_true_test, y_pred_test),
    }

    logger.info("[%s] Train: R²=%.4f, MAE=%.2f, RMSE=%.2f", device_type,
                metrics["train"]["r2"], metrics["train"]["mae"], metrics["train"]["rmse"])
    logger.info("[%s] Val:   R²=%.4f, MAE=%.2f, RMSE=%.2f", device_type,
                metrics["val"]["r2"], metrics["val"]["mae"], metrics["val"]["rmse"])
    logger.info("[%s] Test:  R²=%.4f, MAE=%.2f, RMSE=%.2f", device_type,
                metrics["test"]["r2"], metrics["test"]["mae"], metrics["test"]["rmse"])

    # 训练域配置
    training_domain = {}
    for col in feature_cols:
        if col in train.columns:
            training_domain[col] = {
                "min": float(train[col].min()),
                "max": float(train[col].max()),
            }

    # 特征重要性
    importance = dict(zip(feature_cols, model.feature_importance().tolist()))
    importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))

    return {
        "model": model,
        "metrics": metrics,
        "feature_cols": feature_cols,
        "training_domain": training_domain,
        "feature_importance": importance,
        "num_features": len(feature_cols),
        "num_samples": len(df),
    }


def save_model(result: dict, device_type: str, output_dir: str = "./model_files") -> None:
    """保存模型文件、训练域配置和指标"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 模型文件
    model_path = out / f"{device_type}_residual_model.txt"
    result["model"].save_model(str(model_path))

    # 训练域配置
    domain_path = out / f"{device_type}_training_domain.json"
    with open(domain_path, "w", encoding="utf-8") as f:
        json.dump(result["training_domain"], f, indent=2)

    # 指标与元信息
    meta = {
        "device_type": device_type,
        "num_features": result["num_features"],
        "num_samples": result["num_samples"],
        "metrics": result["metrics"],
        "feature_importance": result["feature_importance"],
        "feature_cols": result["feature_cols"],
    }
    meta_path = out / f"{device_type}_model_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    logger.info("[%s] 模型保存完成: %s", device_type, model_path)
