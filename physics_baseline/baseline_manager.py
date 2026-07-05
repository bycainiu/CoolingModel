"""
机理基线统一入口 - 拟合四类设备的物理基线并保存参数
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from common.logger import setup_logger
from physics_baseline.pump_baseline import fit_pump_baseline, predict_pump_baseline
from physics_baseline.ct_baseline import fit_ct_baseline, predict_ct_baseline
from physics_baseline.chiller_baseline import (
    fit_chiller_baseline,
    predict_chiller_baseline,
    predict_chiller_cop,
)

logger = setup_logger("physics_all")


def fit_all_baselines(features: dict) -> dict:
    """
    拟合四类设备的机理基线

    参数:
        features: {type: DataFrame} 四类特征表

    返回:
        dict: 每类设备的拟合结果 {type: {params, metrics, y_phy, y_residual}}
    """
    results = {}

    # 冷冻泵
    chp_df = features.get("chp")
    if chp_df is not None and len(chp_df) > 20:
        result = fit_pump_baseline(
            chp_df,
            freq_cols=["freq_chp1", "freq_chp2"],
            power_cols=["power_chp1", "power_chp2"],
            run_flag_cols=["run_flag_chp1", "run_flag_chp2"],
            power_total_col="power_chp_total",
        )
        y_phy = predict_pump_baseline(
            chp_df, result["params"],
            freq_cols=["freq_chp1", "freq_chp2"],
            run_flag_cols=["run_flag_chp1", "run_flag_chp2"],
        )
        result["y_phy"] = y_phy
        result["y_residual"] = chp_df["power_chp_total"].values - y_phy
        results["chp"] = result

    # 冷却泵
    cwp_df = features.get("cwp")
    if cwp_df is not None and len(cwp_df) > 20:
        result = fit_pump_baseline(
            cwp_df,
            freq_cols=["freq_cwp1", "freq_cwp2"],
            power_cols=["power_cwp1", "power_cwp2"],
            run_flag_cols=["run_flag_cwp1", "run_flag_cwp2"],
            power_total_col="power_cwp_total",
        )
        y_phy = predict_pump_baseline(
            cwp_df, result["params"],
            freq_cols=["freq_cwp1", "freq_cwp2"],
            run_flag_cols=["run_flag_cwp1", "run_flag_cwp2"],
        )
        result["y_phy"] = y_phy
        result["y_residual"] = cwp_df["power_cwp_total"].values - y_phy
        results["cwp"] = result

    # 冷却塔
    ct_df = features.get("ct")
    if ct_df is not None and len(ct_df) > 20:
        result = fit_ct_baseline(
            ct_df,
            freq_cols=["freq_ct1", "freq_ct2"],
            power_cols=["power_ct1", "power_ct2"],
            run_flag_cols=["run_flag_ct1", "run_flag_ct2"],
            power_total_col="power_ct_total",
        )
        y_phy = predict_ct_baseline(
            ct_df, result["params"],
            freq_cols=["freq_ct1", "freq_ct2"],
            run_flag_cols=["run_flag_ct1", "run_flag_ct2"],
        )
        result["y_phy"] = y_phy
        result["y_residual"] = ct_df["power_ct_total"].values - y_phy
        results["ct"] = result

    # 冷机
    chiller_df = features.get("chiller")
    if chiller_df is not None and len(chiller_df) > 20:
        result = fit_chiller_baseline(chiller_df)
        model = result.pop("model", None)
        y_phy = predict_chiller_baseline(chiller_df, model)
        result["y_phy"] = y_phy
        result["y_residual"] = chiller_df["power_chiller_total"].values - y_phy
        result["model_object"] = model
        results["chiller"] = result

    return results


def save_baselines(results: dict, output_dir: str = "./model_files/baselines") -> None:
    """保存机理基线参数和模型"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for device_type, result in results.items():
        # 保存参数 JSON
        params = {k: v for k, v in result.items() if k in ("params", "metrics", "coefficients")}
        params_path = out / f"{device_type}_physics_params.json"
        with open(params_path, "w", encoding="utf-8") as f:
            json.dump(params, f, ensure_ascii=False, indent=2, default=str)

        # 保存模型对象（冷机用 Ridge）
        model = result.get("model_object")
        if model is not None:
            model_path = out / f"{device_type}_physics_model.pkl"
            joblib.dump(model, model_path)

        logger.info("保存 %s 机理基线参数: %s", device_type, params_path)

    logger.info("所有机理基线参数保存完成")
