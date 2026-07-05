"""
特征工程 - 冷冻泵 (CHP) 特征表生成
输出: features_chp
"""
import numpy as np
import pandas as pd

from common.config import get_config
from common.logger import setup_logger

logger = setup_logger("features_chp")

PHYSICS = get_config()["physics"]
WATER_DENSITY = PHYSICS["water_density"]  # 1000 kg/m³
WATER_CP = PHYSICS["water_cp"]            # 4.186 kJ/(kg·K)


def generate_features_chp(df: pd.DataFrame) -> pd.DataFrame:
    """
    从 DWD 清洗表生成冷冻泵特征表

    输入特征:
      - 设备槽位: freq_chp1, freq_chp2, pt_chp1_1/2/3, pt_chp2_1/2/3
      - 系统共享: ft_ch, te_chs, te_chr, pt_chs, pt_chr, valve_ch_bp
      - 派生: run_count, freq_sum_active, freq_mean_active, freq_max_active,
              delta_t_ch, delta_p_ch, dp_chp1, dp_chp2

    标签:
      - power_chp_total = power_chp1 + power_chp2
    """
    feat = pd.DataFrame()
    feat["time_point"] = df["time_point"]

    # ===== 设备槽位字段 =====
    feat["freq_chp1"] = df.get("CHP1_Com.电机频率", np.nan)
    feat["freq_chp2"] = df.get("CHP2_Com.电机频率", np.nan)

    # 压力点
    feat["pt_chp1_1"] = df.get("db_sensors_PT_CHP1_1.PV", np.nan)
    feat["pt_chp1_2"] = df.get("db_sensors_PT_CHP1_2.PV", np.nan)
    feat["pt_chp1_3"] = df.get("db_sensors_PT_CHP1_3.PV", np.nan)
    feat["pt_chp2_1"] = df.get("db_sensors_PT_CHP2_1.PV", np.nan)
    feat["pt_chp2_2"] = df.get("db_sensors_PT_CHP2_2.PV", np.nan)
    feat["pt_chp2_3"] = df.get("db_sensors_PT_CHP2_3.PV", np.nan)

    # ===== 系统共享字段 =====
    feat["ft_ch"] = df.get("db_sensors_FT_CH_1.PV", np.nan)
    feat["te_chs"] = df.get("db_sensors_TE_CHS_1.PV", np.nan)
    feat["te_chr"] = df.get("db_sensors_TE_CHR_1.PV", np.nan)
    feat["pt_chs"] = df.get("db_sensors_PT_CHS_1.PV", np.nan)
    feat["pt_chr"] = df.get("db_sensors_PT_CHR_1.PV", np.nan)
    feat["valve_ch_bp"] = df.get("db_valves_MAV_CH_BP.FBK", np.nan)

    # ===== 运行标志 =====
    feat["run_flag_chp1"] = df.get("run_flag_chp1", 0)
    feat["run_flag_chp2"] = df.get("run_flag_chp2", 0)
    feat["run_count_chp"] = df.get("run_count_chp", 0)

    # ===== 派生特征 =====
    # 激活频率统计
    f1 = feat["freq_chp1"].fillna(0) * feat["run_flag_chp1"]
    f2 = feat["freq_chp2"].fillna(0) * feat["run_flag_chp2"]

    feat["freq_sum_active"] = f1 + f2
    feat["run_count_chp_safe"] = feat["run_count_chp"].replace(0, np.nan)
    feat["freq_mean_active"] = feat["freq_sum_active"] / feat["run_count_chp_safe"]
    feat["freq_max_active"] = np.maximum(f1, f2)
    feat = feat.drop(columns=["run_count_chp_safe"])

    # 温差、压差
    feat["delta_t_ch"] = feat["te_chr"] - feat["te_chs"]
    feat["delta_p_ch"] = feat["pt_chr"] - feat["pt_chs"]

    # 泵前后压差（代理）
    if "pt_chp1_1" in feat.columns and "pt_chp1_3" in feat.columns:
        feat["dp_chp1"] = feat["pt_chp1_3"] - feat["pt_chp1_1"]
    if "pt_chp2_1" in feat.columns and "pt_chp2_3" in feat.columns:
        feat["dp_chp2"] = feat["pt_chp2_3"] - feat["pt_chp2_1"]

    # 运行模式编码
    feat["mode_code"] = (
        feat["run_flag_chp1"].astype(str) + "_" + feat["run_flag_chp2"].astype(str)
    )

    # ===== 标签 =====
    p1 = df.get("CHP1_Com.电机功率", np.nan)
    p2 = df.get("CHP2_Com.电机功率", np.nan)
    feat["power_chp1"] = p1
    feat["power_chp2"] = p2
    feat["power_chp_total"] = p1.fillna(0) + p2.fillna(0)

    # 仅保留有运行设备的样本
    feat = feat[feat["run_count_chp"] > 0].reset_index(drop=True)

    logger.info("冷冻泵特征表生成完成: %d 行, %d 列", len(feat), len(feat.columns))
    return feat
