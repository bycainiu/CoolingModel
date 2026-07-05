"""
机理基线 - 冷却塔
基于风机频率的立方关系 + 热负荷修正

P_CT = Σ run_i * (a_i * f_i³ + b_i * f_i² + c_i)
"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from common.logger import setup_logger

logger = setup_logger("physics_ct")


def ct_poly3(f: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """三次多项式（无常数项）: P = a*f³ + b*f² + c*f"""
    return a * f**3 + b * f**2 + c * f


def fit_ct_baseline(
    df: pd.DataFrame,
    freq_cols: list[str],
    power_cols: list[str],
    run_flag_cols: list[str],
    power_total_col: str,
) -> dict:
    """拟合冷却塔机理基线参数"""
    params = {}

    for i, (freq_col, power_col, run_col) in enumerate(
        zip(freq_cols, power_cols, run_flag_cols)
    ):
        mask = df[run_col] == 1
        subset = df.loc[mask, [freq_col, power_col]].dropna()

        if len(subset) < 10:
            logger.warning("冷却塔 %d 有效样本不足: %d", i + 1, len(subset))
            params[f"unit_{i+1}"] = {"a": 0, "b": 0, "c": 0}
            continue

        f_data = subset[freq_col].values
        p_data = subset[power_col].values

        try:
            popt, _ = curve_fit(
                ct_poly3, f_data, p_data,
                p0=[1.0, 0.0, 0.0],
                maxfev=10000,
            )
            params[f"unit_{i+1}"] = {
                "a": float(popt[0]),
                "b": float(popt[1]),
                "c": float(popt[2]),
            }
            logger.info("冷却塔 %d 拟合完成: a=%.4f, b=%.4f, c=%.4f", i + 1, *popt)
        except Exception as e:
            logger.error("冷却塔 %d 拟合失败: %s", i + 1, e)
            params[f"unit_{i+1}"] = {"a": 0, "b": 0, "c": 0}

    # 总基线预测
    y_phy = np.zeros(len(df))
    for i, (freq_col, run_col) in enumerate(zip(freq_cols, run_flag_cols)):
        p = params[f"unit_{i+1}"]
        f = df[freq_col].fillna(0).values
        run = df[run_col].values
        y_phy += run * ct_poly3(f, p["a"], p["b"], p["c"])

    y_true = df[power_total_col].values
    residual = y_true - y_phy
    metrics = {
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(np.abs(residual))),
        "r2": float(1 - np.sum(residual**2) / max(np.sum((y_true - np.mean(y_true))**2), 1e-10)),
    }

    logger.info("冷却塔基线指标: R²=%.4f, RMSE=%.2f, MAE=%.2f", metrics["r2"], metrics["rmse"], metrics["mae"])

    return {"params": params, "metrics": metrics}


def predict_ct_baseline(df: pd.DataFrame, params: dict, freq_cols: list[str], run_flag_cols: list[str]) -> np.ndarray:
    """用已拟合参数计算冷却塔机理基线预测值"""
    y_phy = np.zeros(len(df))
    for i, (freq_col, run_col) in enumerate(zip(freq_cols, run_flag_cols)):
        p = params[f"unit_{i+1}"]
        f = df[freq_col].fillna(0).values
        run = df[run_col].values
        y_phy += run * ct_poly3(f, p["a"], p["b"], p["c"])
    return y_phy
