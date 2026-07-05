"""
特征工程 - 冷却泵 (CWP) 特征表生成
输出: features_cwp
"""
import numpy as np
import pandas as pd

from common.config import get_config
from common.logger import setup_logger

logger = setup_logger("features_cwp")


def generate_features_cwp(df: pd.DataFrame) -> pd.DataFrame:
    """
    从 DWD 清洗表生成冷却泵特征表

    输入特征:
      - 设备槽位: freq_cwp1, freq_cwp2, pt_cwp1_1/2/3, pt_cwp2_1/2/3
      - 系统共享: ft_cw, te_cws, te_cwr, pt_cws, pt_cwr, 冷机冷却水阀, valve_cw_bp
      - 派生: run_count, freq_sum_active, freq_mean_active, delta_t_cw, delta_p_cw,
              cw_valve_open_sum, dp_cwp1, dp_cwp2

    标签:
      - power_cwp_total = power_cwp1 + power_cwp2
    """
    feat = pd.DataFrame()
    feat["time_point"] = df["time_point"]

    # ===== 设备槽位 =====
    feat["freq_cwp1"] = df.get("CWP1_Com.电机频率", np.nan)
    feat["freq_cwp2"] = df.get("CWP2_Com.电机频率", np.nan)

    feat["pt_cwp1_1"] = df.get("db_sensors_PT_CWP1_1.PV", np.nan)
    feat["pt_cwp1_2"] = df.get("db_sensors_PT_CWP1_2.PV", np.nan)
    feat["pt_cwp1_3"] = df.get("db_sensors_PT_CWP1_3.PV", np.nan)
    feat["pt_cwp2_1"] = df.get("db_sensors_PT_CWP2_1.PV", np.nan)
    feat["pt_cwp2_2"] = df.get("db_sensors_PT_CWP2_2.PV", np.nan)
    feat["pt_cwp2_3"] = df.get("db_sensors_PT_CWP2_3.PV", np.nan)

    # ===== 系统共享 =====
    feat["ft_cw"] = df.get("db_sensors_FT_CW_1.PV", np.nan)
    feat["te_cws"] = df.get("db_sensors_TE_CWS_1.PV", np.nan)
    feat["te_cwr"] = df.get("db_sensors_TE_CWR_1.PV", np.nan)
    feat["pt_cws"] = df.get("db_sensors_PT_CWS_1.PV", np.nan)
    feat["pt_cwr"] = df.get("db_sensors_PT_CWR_1.PV", np.nan)
    feat["valve_cw_bp"] = df.get("db_valves_MAV_CW_BP.FBK", np.nan)

    # 冷机冷却水阀开度（用于修正冷却泵工况）
    valve_cols = [
        "db_valves_MAV_CLR1_CW_1.FBK",
        "db_valves_MAV_CLR1_CW_2.FBK",
        "db_valves_MAV_CLR2_CW_1.FBK",
        "db_valves_MAV_CLR2_CW_2.FBK",
    ]
    valve_vals = [df.get(c, 0) for c in valve_cols if c in df.columns]
    if valve_vals:
        feat["cw_valve_open_sum"] = sum(v.fillna(0) for v in valve_vals)

    # ===== 运行标志 =====
    feat["run_flag_cwp1"] = df.get("run_flag_cwp1", 0)
    feat["run_flag_cwp2"] = df.get("run_flag_cwp2", 0)
    feat["run_count_cwp"] = df.get("run_count_cwp", 0)

    # ===== 派生特征 =====
    f1 = feat["freq_cwp1"].fillna(0) * feat["run_flag_cwp1"]
    f2 = feat["freq_cwp2"].fillna(0) * feat["run_flag_cwp2"]

    feat["freq_sum_active"] = f1 + f2
    feat["run_count_cwp_safe"] = feat["run_count_cwp"].replace(0, np.nan)
    feat["freq_mean_active"] = feat["freq_sum_active"] / feat["run_count_cwp_safe"]
    feat["freq_max_active"] = np.maximum(f1, f2)
    feat = feat.drop(columns=["run_count_cwp_safe"])

    feat["delta_t_cw"] = feat["te_cwr"] - feat["te_cws"]
    feat["delta_p_cw"] = feat["pt_cwr"] - feat["pt_cws"]

    if "pt_cwp1_1" in feat.columns and "pt_cwp1_3" in feat.columns:
        feat["dp_cwp1"] = feat["pt_cwp1_3"] - feat["pt_cwp1_1"]
    if "pt_cwp2_1" in feat.columns and "pt_cwp2_3" in feat.columns:
        feat["dp_cwp2"] = feat["pt_cwp2_3"] - feat["pt_cwp2_1"]

    feat["mode_code"] = (
        feat["run_flag_cwp1"].astype(str) + "_" + feat["run_flag_cwp2"].astype(str)
    )

    # ===== 标签 =====
    p1 = df.get("CWP1_Com.电机功率", np.nan)
    p2 = df.get("CWP2_Com.电机功率", np.nan)
    feat["power_cwp1"] = p1
    feat["power_cwp2"] = p2
    feat["power_cwp_total"] = p1.fillna(0) + p2.fillna(0)

    feat = feat[feat["run_count_cwp"] > 0].reset_index(drop=True)

    logger.info("冷却泵特征表生成完成: %d 行, %d 列", len(feat), len(feat.columns))
    return feat
