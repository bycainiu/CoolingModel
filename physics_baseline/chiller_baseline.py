"""
机理基线 - 冷机
半经验 EIR 模型:

P_phy = α0 + α1*PLR + α2*PLR² + α3*Lift + α4*Lift² + α5*T_chw_s + α6*T_cw_r

COP_phy = Q_chw / P_phy
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from common.logger import setup_logger

logger = setup_logger("physics_chiller")


def build_chiller_features(df: pd.DataFrame) -> pd.DataFrame:
    """构建冷机机理基线的特征矩阵"""
    X = pd.DataFrame()

    # PLR 及其平方
    X["plr"] = df["plr_proxy"].fillna(0)
    X["plr2"] = X["plr"] ** 2

    # Lift - 使用激活冷机的平均 Lift
    lift_cols = [c for c in df.columns if c.startswith("lift_mc")]
    if lift_cols:
        X["lift"] = df[lift_cols].mean(axis=1).fillna(0)
    else:
        X["lift"] = 0
    X["lift2"] = X["lift"] ** 2

    # 冷冻水供水温度
    X["t_chw_s"] = df.get("te_chs", 0)
    if isinstance(X["t_chw_s"], (int, float)):
        X["t_chw_s"] = 0

    # 冷却水回水温度
    X["t_cw_r"] = df.get("te_cwr", 0)
    if isinstance(X["t_cw_r"], (int, float)):
        X["t_cw_r"] = 0

    X = X.fillna(0)
    return X


def fit_chiller_baseline(df: pd.DataFrame) -> dict:
    """
    拟合冷机半经验功率基线

    返回:
        dict: {
            "coefficients": {α0, α1, ..., α6},
            "metrics": {rmse, mae, r2},
            "q_rated_proxy": float  # 用于 PLR 计算的额定冷量代理
        }
    """
    # 准备数据 - 仅保留有冷量数据的样本
    mask = (df["q_chw"] > 0) & (df["power_chiller_total"] > 0)
    subset = df.loc[mask].copy()

    if len(subset) < 20:
        logger.error("冷机有效样本不足: %d", len(subset))
        return {"coefficients": {}, "metrics": {"rmse": 0, "mae": 0, "r2": 0}, "q_rated_proxy": 0}

    X = build_chiller_features(subset)
    y = subset["power_chiller_total"].values

    # Ridge 回归（正则化防止过拟合）
    model = Ridge(alpha=1.0)
    model.fit(X.values, y)

    feature_names = X.columns.tolist()
    coefficients = {
        "alpha_0": float(model.intercept_),
    }
    for name, coef in zip(feature_names, model.coef_):
        coefficients[f"alpha_{feature_names.index(name)+1}_{name}"] = float(coef)

    # 预测与评估
    y_phy = model.predict(X.values)
    residual = y - y_phy

    metrics = {
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(np.abs(residual))),
        "r2": float(1 - np.sum(residual**2) / max(np.sum((y - np.mean(y))**2), 1e-10)),
    }

    logger.info("冷机功率基线指标: R²=%.4f, RMSE=%.2f, MAE=%.2f", metrics["r2"], metrics["rmse"], metrics["mae"])

    return {
        "coefficients": coefficients,
        "metrics": metrics,
        "model": model,
    }


def predict_chiller_baseline(df: pd.DataFrame, model) -> np.ndarray:
    """用已拟合模型计算冷机功率基线预测值"""
    X = build_chiller_features(df)
    return model.predict(X.values)


def predict_chiller_cop(df: pd.DataFrame, power_pred: np.ndarray) -> np.ndarray:
    """计算 COP 预测值: Q_chw / P_chiller"""
    q_kw = df["q_chw"].values
    p_kw = power_pred / 1000.0  # W -> kW
    cop = np.where(p_kw > 0.1, q_kw / p_kw, np.nan)
    return cop
