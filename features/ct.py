"""
特征工程 - 冷却塔 (CT) 特征表生成
输出: features_ct
"""
import numpy as np
import pandas as pd

from common.config import get_config
from common.logger import setup_logger

logger = setup_logger("features_ct")

PHYSICS = get_config()["physics"]
WATER_DENSITY = PHYSICS["water_density"]
WATER_CP = PHYSICS["water_cp"]


def generate_features_ct(df: pd.DataFrame) -> pd.DataFrame:
    """
    从 DWD 清洗表生成冷却塔特征表

    输入特征:
      - 设备槽位: freq_ct1, freq_ct2, level_ct1/ct2, temp_ct1/ct2, 阀门状态
      - 系统共享: te_cws, te_cwr, 环境点(te_out, ht_out, ts_out)
      - 派生: run_count, freq_sum_active, freq_mean_active, tower_level_mean,
              tower_basin_temp_mean, tower_mode_code, Q_rej_proxy

    标签:
      - power_ct_total = power_ct1 + power_ct2
    """
    feat = pd.DataFrame()
    feat["time_point"] = df["time_point"]

    # ===== 设备槽位 =====
    feat["freq_ct1"] = df.get("CT1_Com.电机频率", np.nan)
    feat["freq_ct2"] = df.get("CT2_Com.电机频率", np.nan)

    # 液位
    feat["level_ct1"] = df.get("db_sensors_LT_CT01_1.PV", np.nan)
    feat["level_ct2"] = df.get("db_sensors_LT_CT02_1.PV", np.nan)

    # 塔体温度
    feat["temp_ct1"] = df.get("db_sensors_TE_CT01_1.PV", np.nan)
    feat["temp_ct2"] = df.get("db_sensors_TE_CT02_1.PV", np.nan)

    # 阀门状态码
    feat["valve_ct1_ac1"] = df.get("db_valves_MBV_CT01_AC_1.STA_CODE", np.nan)
    feat["valve_ct1_ac2"] = df.get("db_valves_MBV_CT01_AC_2.STA_CODE", np.nan)
    feat["valve_ct2_ac1"] = df.get("db_valves_MBV_CT02_AC_1.STA_CODE", np.nan)
    feat["valve_ct2_ac2"] = df.get("db_valves_MBV_CT02_AC_2.STA_CODE", np.nan)

    # ===== 系统共享 =====
    feat["te_cws"] = df.get("db_sensors_TE_CWS_1.PV", np.nan)
    feat["te_cwr"] = df.get("db_sensors_TE_CWR_1.PV", np.nan)
    feat["ft_cw"] = df.get("db_sensors_FT_CW_1.PV", np.nan)

    # 环境点
    feat["te_out"] = df.get("db_sensors_TE_OUT.PV", np.nan)
    feat["ht_out"] = df.get("db_sensors_HT_OUT.PV", np.nan)
    feat["ts_out"] = df.get("db_sensors_TS_OUT.PV", np.nan)

    # ===== 运行标志 =====
    feat["run_flag_ct1"] = df.get("run_flag_ct1", 0)
    feat["run_flag_ct2"] = df.get("run_flag_ct2", 0)
    feat["run_count_ct"] = df.get("run_count_ct", 0)

    # ===== 派生特征 =====
    f1 = feat["freq_ct1"].fillna(0) * feat["run_flag_ct1"]
    f2 = feat["freq_ct2"].fillna(0) * feat["run_flag_ct2"]

    feat["freq_sum_active"] = f1 + f2
    feat["run_count_ct_safe"] = feat["run_count_ct"].replace(0, np.nan)
    feat["freq_mean_active"] = feat["freq_sum_active"] / feat["run_count_ct_safe"]
    feat["freq_max_active"] = np.maximum(f1, f2)
    feat = feat.drop(columns=["run_count_ct_safe"])

    # 塔池均值
    feat["tower_level_mean"] = feat[["level_ct1", "level_ct2"]].mean(axis=1)
    feat["tower_basin_temp_mean"] = feat[["temp_ct1", "temp_ct2"]].mean(axis=1)

    # 模式编码
    feat["tower_mode_code"] = (
        feat["run_flag_ct1"].astype(str) + "_" + feat["run_flag_ct2"].astype(str)
    )

    # 热负荷代理: Q_rej_proxy = rho * cp * FT_CW * (T_CWR - T_CWS)
    # FT 单位 m³/h -> m³/s: / 3600
    # 结果单位: kW
    ft_cw_m3s = feat["ft_cw"].fillna(0) / 3600.0
    delta_t = (feat["te_cwr"] - feat["te_cws"]).fillna(0)
    feat["q_rej_proxy"] = WATER_DENSITY * WATER_CP * ft_cw_m3s * delta_t

    # ===== 标签 =====
    p1 = df.get("CT1_Com.电机功率", np.nan)
    p2 = df.get("CT2_Com.电机功率", np.nan)
    feat["power_ct1"] = p1
    feat["power_ct2"] = p2
    feat["power_ct_total"] = p1.fillna(0) + p2.fillna(0)

    feat = feat[feat["run_count_ct"] > 0].reset_index(drop=True)

    logger.info("冷却塔特征表生成完成: %d 行, %d 列", len(feat), len(feat.columns))
    return feat
