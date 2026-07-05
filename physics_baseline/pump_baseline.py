"""
机理基线 - 泵类设备（冷冻泵/冷却泵统一）
基于相似定律: P ∝ n³

P_pump = Σ run_i * (a_i * f_i³ + b_i * f_i² + c_i * f_i + d_i)
"""
import json
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from common.logger import setup_logger

logger = setup_logger("physics_pump")


def pump_poly3(f: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    """三次多项式: P = a*f³ + b*f² + c*f + d"""
    return a * f**3 + b * f**2 + c * f + d


def fit_pump_baseline(
    df: pd.DataFrame,
    freq_cols: list[str],
    power_cols: list[str],
    run_flag_cols: list[str],
    power_total_col: str,
) -> dict:
    """
    拟合泵类机理基线参数

    参数:
        df: 特征表 DataFrame
        freq_cols: 各设备频率列名列表
        power_cols: 各设备功率列名列表
        run_flag_cols: 各设备运行标志列名列表
        power_total_col: 总功率列名

    返回:
        dict: {
            "params": {设备序号: {a, b, c, d}},
            "metrics": {rmse, mae, r2}
        }
    """
    params = {}

    for i, (freq_col, power_col, run_col) in enumerate(
        zip(freq_cols, power_cols, run_flag_cols)
    ):
        # 仅用该设备运行时的数据拟合
        mask = df[run_col] == 1
        subset = df.loc[mask, [freq_col, power_col]].dropna()

        if len(subset) < 10:
            logger.warning("设备 %d 有效样本不足: %d", i + 1, len(subset))
            params[f"unit_{i+1}"] = {"a": 0, "b": 0, "c": 0, "d": 0}
            continue

        f_data = subset[freq_col].values
        p_data = subset[power_col].values

        try:
            popt, _ = curve_fit(
                pump_poly3, f_data, p_data,
                p0=[1.0, 0.0, 0.0, 0.0],
                maxfev=10000,
            )
            params[f"unit_{i+1}"] = {
                "a": float(popt[0]),
                "b": float(popt[1]),
                "c": float(popt[2]),
                "d": float(popt[3]),
            }
            logger.info(
                "设备 %d 拟合完成: a=%.4f, b=%.4f, c=%.4f, d=%.4f",
                i + 1, *popt,
            )
        except Exception as e:
            logger.error("设备 %d 拟合失败: %s", i + 1, e)
            params[f"unit_{i+1}"] = {"a": 0, "b": 0, "c": 0, "d": 0}

    # 计算总基线预测
    y_phy = np.zeros(len(df))
    for i, (freq_col, run_col) in enumerate(zip(freq_cols, run_flag_cols)):
        p = params[f"unit_{i+1}"]
        f = df[freq_col].fillna(0).values
        run = df[run_col].values
        y_phy += run * pump_poly3(f, p["a"], p["b"], p["c"], p["d"])

    # 评估指标
    y_true = df[power_total_col].values
    residual = y_true - y_phy
    metrics = {
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(np.abs(residual))),
        "r2": float(1 - np.sum(residual**2) / max(np.sum((y_true - np.mean(y_true))**2), 1e-10)),
    }

    logger.info("泵类基线指标: R²=%.4f, RMSE=%.2f, MAE=%.2f", metrics["r2"], metrics["rmse"], metrics["mae"])

    return {"params": params, "metrics": metrics}


def predict_pump_baseline(df: pd.DataFrame, params: dict, freq_cols: list[str], run_flag_cols: list[str]) -> np.ndarray:
    """用已拟合参数计算泵类机理基线预测值"""
    y_phy = np.zeros(len(df))
    for i, (freq_col, run_col) in enumerate(zip(freq_cols, run_flag_cols)):
        p = params[f"unit_{i+1}"]
        f = df[freq_col].fillna(0).values
        run = df[run_col].values
        y_phy += run * pump_poly3(f, p["a"], p["b"], p["c"], p["d"])
    return y_phy
