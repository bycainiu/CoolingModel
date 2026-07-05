"""
特征工程 - 冷机 (Chiller) 特征表生成
输出: features_chiller
"""
import numpy as np
import pandas as pd

from common.config import get_config
from common.logger import setup_logger

logger = setup_logger("features_chiller")

PHYSICS = get_config()["physics"]
WATER_DENSITY = PHYSICS["water_density"]
WATER_CP = PHYSICS["water_cp"]


def _add_mc_fields(feat: pd.DataFrame, df: pd.DataFrame, n: int) -> None:
    """将单台冷机的字段加入特征表"""
    prefix = f"db_CLR_io_MediaCom{n}."

    # 运行状态
    feat[f"run_status_mc{n}"] = df.get(f"{prefix}机组当前运行状态", np.nan)
    feat[f"freq_mc{n}"] = df.get(f"{prefix}频率反馈", np.nan)
    feat[f"guide_vane_mc{n}"] = df.get(f"{prefix}导叶开度反馈", np.nan)
    feat[f"ctrl_temp_mc{n}"] = df.get(f"{prefix}控制温度", np.nan)
    feat[f"target_temp_mc{n}"] = df.get(f"{prefix}目标温度", np.nan)
    feat[f"set_temp_mc{n}"] = df.get(f"{prefix}设定温度", np.nan)
    feat[f"load_limit_mc{n}"] = df.get(f"{prefix}用户负荷限制值", np.nan)

    # 冷凝器
    feat[f"cond_out_temp_mc{n}"] = df.get(f"{prefix}冷凝器出水温度", np.nan)
    feat[f"cond_in_temp_mc{n}"] = df.get(f"{prefix}冷凝器进水温度", np.nan)
    feat[f"cond_td_mc{n}"] = df.get(f"{prefix}冷凝器端温差", np.nan)
    feat[f"cond_sat_temp_mc{n}"] = df.get(f"{prefix}冷凝器饱和温度", np.nan)
    feat[f"cond_press_mc{n}"] = df.get(f"{prefix}冷凝压力", np.nan)

    # 蒸发器
    feat[f"evap_out_temp_mc{n}"] = df.get(f"{prefix}蒸发器出水温度", np.nan)
    feat[f"evap_in_temp_mc{n}"] = df.get(f"{prefix}蒸发器进水温度", np.nan)
    feat[f"evap_td_mc{n}"] = df.get(f"{prefix}蒸发器端温差", np.nan)
    feat[f"evap_sat_temp_mc{n}"] = df.get(f"{prefix}蒸发器饱和温度", np.nan)
    feat[f"evap_press_mc{n}"] = df.get(f"{prefix}蒸发压力", np.nan)

    # 吸排气
    feat[f"discharge_temp_mc{n}"] = df.get(f"{prefix}排气温度", np.nan)
    feat[f"suction_temp_mc{n}"] = df.get(f"{prefix}吸气温度", np.nan)
    feat[f"discharge_sh_mc{n}"] = df.get(f"{prefix}排气过热度", np.nan)
    feat[f"suction_sh_mc{n}"] = df.get(f"{prefix}吸气过热度", np.nan)

    # 阀门与液位
    feat[f"hot_gas_valve_mc{n}"] = df.get(f"{prefix}热气旁通阀开度", np.nan)
    feat[f"level_valve_mc{n}"] = df.get(f"{prefix}液位阀开度", np.nan)
    feat[f"level_feedback_mc{n}"] = df.get(f"{prefix}液位反馈", np.nan)

    # 油温油压绕组
    feat[f"oil_temp_mc{n}"] = df.get(f"{prefix}供油温度", np.nan)
    feat[f"oil_press_mc{n}"] = df.get(f"{prefix}供油压力", np.nan)
    feat[f"winding_temp_mc{n}"] = df.get(f"{prefix}压缩机绕组温度", np.nan)
    feat[f"restart_wait_mc{n}"] = df.get(f"{prefix}再启动需等待", np.nan)


def generate_features_chiller(df: pd.DataFrame) -> pd.DataFrame:
    """
    从 DWD 清洗表生成冷机特征表

    输入特征:
      - 冷机槽位字段（MC1/MC2 各约30个点位）
      - 系统共享字段（流量、温压、阀位、环境）
      - 派生字段（run_count, Q_chw, delta_T, Lift, PLR_proxy 等）

    标签:
      - power_chiller_total = vfd_power_mc1 + vfd_power_mc2
      - cop_group = Q_chw / power_chiller_total
    """
    feat = pd.DataFrame()
    feat["time_point"] = df["time_point"]

    # ===== 冷机1号 =====
    _add_mc_fields(feat, df, 1)

    # ===== 冷机2号 =====
    _add_mc_fields(feat, df, 2)

    # ===== 系统共享字段 =====
    feat["ft_ch"] = df.get("db_sensors_FT_CH_1.PV", np.nan)
    feat["ft_cw"] = df.get("db_sensors_FT_CW_1.PV", np.nan)

    feat["te_chs"] = df.get("db_sensors_TE_CHS_1.PV", np.nan)
    feat["te_chr"] = df.get("db_sensors_TE_CHR_1.PV", np.nan)
    feat["te_cws"] = df.get("db_sensors_TE_CWS_1.PV", np.nan)
    feat["te_cwr"] = df.get("db_sensors_TE_CWR_1.PV", np.nan)

    feat["pt_chs"] = df.get("db_sensors_PT_CHS_1.PV", np.nan)
    feat["pt_chr"] = df.get("db_sensors_PT_CHR_1.PV", np.nan)
    feat["pt_cws"] = df.get("db_sensors_PT_CWS_1.PV", np.nan)
    feat["pt_cwr"] = df.get("db_sensors_PT_CWR_1.PV", np.nan)

    # 冷机侧温压点
    for i in [1, 2]:
        for side in ["ch", "cw"]:
            for direction in ["s", "r"]:
                te_col = f"db_sensors_TE_CH{i}_{side.upper()}_{direction.upper()}.PV"
                pt_col = f"db_sensors_PT_CH{i}_{side.upper()}_{direction.upper()}.PV"
                feat[f"te_ch{i}_{side}_{direction}"] = df.get(te_col, np.nan)
                feat[f"pt_ch{i}_{side}_{direction}"] = df.get(pt_col, np.nan)

    # 冷机冷却水阀
    feat["valve_clr1_cw1"] = df.get("db_valves_MAV_CLR1_CW_1.FBK", np.nan)
    feat["valve_clr1_cw2"] = df.get("db_valves_MAV_CLR1_CW_2.FBK", np.nan)
    feat["valve_clr2_cw1"] = df.get("db_valves_MAV_CLR2_CW_1.FBK", np.nan)
    feat["valve_clr2_cw2"] = df.get("db_valves_MAV_CLR2_CW_2.FBK", np.nan)

    # 环境
    feat["te_out"] = df.get("db_sensors_TE_OUT.PV", np.nan)
    feat["ht_out"] = df.get("db_sensors_HT_OUT.PV", np.nan)

    # ===== 运行标志 =====
    feat["run_flag_mc1"] = df.get("run_flag_mc1", 0)
    feat["run_flag_mc2"] = df.get("run_flag_mc2", 0)
    feat["chiller_run_count"] = df.get("run_count_mc", 0)

    # ===== 派生特征 =====
    # 冷冻水侧温差
    feat["delta_t_ch"] = feat["te_chr"] - feat["te_chs"]
    feat["delta_t_cw"] = feat["te_cwr"] - feat["te_cws"]

    # 冷量: Q_chw = rho * cp * FT_CH * delta_T_CH
    # FT 单位 m³/h -> m³/s: / 3600
    # 结果单位: kW
    ft_ch_m3s = feat["ft_ch"].fillna(0) / 3600.0
    feat["q_chw"] = WATER_DENSITY * WATER_CP * ft_ch_m3s * feat["delta_t_ch"].fillna(0)

    # 提升温差 (Lift) - 每台冷机
    for i in [1, 2]:
        feat[f"lift_mc{i}"] = (
            feat[f"cond_sat_temp_mc{i}"] - feat[f"evap_sat_temp_mc{i}"]
        )

    # 导叶开度均值（激活设备）
    gv1 = feat["guide_vane_mc1"].fillna(0) * feat["run_flag_mc1"]
    gv2 = feat["guide_vane_mc2"].fillna(0) * feat["run_flag_mc2"]
    rc_safe = feat["chiller_run_count"].replace(0, np.nan)
    feat["guide_vane_mean_active"] = (gv1 + gv2) / rc_safe

    # 频率均值（激活设备）
    fr1 = feat["freq_mc1"].fillna(0) * feat["run_flag_mc1"]
    fr2 = feat["freq_mc2"].fillna(0) * feat["run_flag_mc2"]
    feat["freq_mean_active"] = (fr1 + fr2) / rc_safe

    # PLR 代理: Q_chw / Q_rated
    # Q_rated 暂用训练数据的 95 分位作为代理
    # 后续可在机理基线模块中替换为实际额定冷量
    q_rated_proxy = feat["q_chw"].quantile(0.95) if len(feat) > 0 else 1.0
    feat["plr_proxy"] = feat["q_chw"] / max(q_rated_proxy, 1e-6)

    # 运行模式编码
    feat["mode_code"] = (
        feat["run_flag_mc1"].astype(str) + "_" + feat["run_flag_mc2"].astype(str)
    )

    # ===== 标签 =====
    # 冷机功率标签：使用变频器输出功率
    vp1 = df.get("db_CLR_io_MediaCom1.变频器输出功率", np.nan)
    vp2 = df.get("db_CLR_io_MediaCom2.变频器输出功率", np.nan)
    feat["vfd_power_mc1"] = vp1
    feat["vfd_power_mc2"] = vp2
    feat["power_chiller_total"] = vp1.fillna(0) + vp2.fillna(0)

    # COP: Q_chw / P_chiller (kW / kW)
    # 功率单位可能是 W，需要转换为 kW
    p_kw = feat["power_chiller_total"] / 1000.0
    feat["cop_group"] = np.where(
        p_kw > 0.1,
        feat["q_chw"] / p_kw,
        np.nan,
    )

    # 仅保留有冷机运行的样本
    feat = feat[feat["chiller_run_count"] > 0].reset_index(drop=True)

    logger.info("冷机特征表生成完成: %d 行, %d 列", len(feat), len(feat.columns))
    return feat
