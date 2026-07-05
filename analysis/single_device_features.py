"""
单设备特征拆分
"""
from __future__ import annotations

import pandas as pd

from analysis.device_registry import get_device_config
from features.chiller import generate_features_chiller
from features.chp import generate_features_chp
from features.ct import generate_features_ct
from features.cwp import generate_features_cwp


def _base_record(row: dict, device_code: str) -> dict:
    cfg = get_device_config(device_code)
    record = {
        "time_point": row.get("time_point"),
        "device_code": cfg["device_code"],
        "device_name": cfg["device_name"],
        "device_type": cfg["device_type"],
        "metric_type": cfg["metric_type"],
        "x_feature": cfg["default_x_feature"],
    }
    return record


def _plr_proxy(row: dict) -> float:
    ft_ch = float(row.get("db_sensors_FT_CH_1.PV", 0) or 0)
    te_chs = float(row.get("db_sensors_TE_CHS_1.PV", 0) or 0)
    te_chr = float(row.get("db_sensors_TE_CHR_1.PV", 0) or 0)
    q_chw = 1000.0 * 4.186 * (ft_ch / 3600.0) * (te_chr - te_chs)
    q_rated_proxy = 1600.0
    return q_chw / q_rated_proxy if q_rated_proxy else 0.0


def _safe_float(value) -> float:
    if value is None or pd.isna(value):
        return 0.0
    return float(value)


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    result = numerator / denominator.where(denominator > 0)
    return result.fillna(0.0)


def build_single_device_record(row: dict, device_code: str) -> dict:
    record = _base_record(row, device_code)

    if device_code == "CHP1":
        record["x_value"] = row.get("CHP1_Com.电机频率")
        record["y_actual"] = row.get("CHP1_Com.电机功率")
    elif device_code == "CHP2":
        record["x_value"] = row.get("CHP2_Com.电机频率")
        record["y_actual"] = row.get("CHP2_Com.电机功率")
    elif device_code == "CWP1":
        record["x_value"] = row.get("CWP1_Com.电机频率")
        record["y_actual"] = row.get("CWP1_Com.电机功率")
    elif device_code == "CWP2":
        record["x_value"] = row.get("CWP2_Com.电机频率")
        record["y_actual"] = row.get("CWP2_Com.电机功率")
    elif device_code == "CT1":
        record["x_value"] = row.get("CT1_Com.电机频率")
        record["y_actual"] = row.get("CT1_Com.电机功率")
    elif device_code == "CT2":
        record["x_value"] = row.get("CT2_Com.电机频率")
        record["y_actual"] = row.get("CT2_Com.电机功率")
    elif device_code == "MC1":
        record["x_value"] = _plr_proxy(row)
        record["y_actual"] = row.get("db_CLR_io_MediaCom1.变频器输出功率")
    elif device_code == "MC2":
        record["x_value"] = _plr_proxy(row)
        record["y_actual"] = row.get("db_CLR_io_MediaCom2.变频器输出功率")
    else:
        raise KeyError(f"未知设备: {device_code}")

    return record


def build_single_device_frame(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for row in df.to_dict(orient="records"):
        for device in ("CHP1", "CHP2", "CWP1", "CWP2", "CT1", "CT2", "MC1", "MC2"):
            records.append(build_single_device_record(row, device))
    return pd.DataFrame(records)


def build_display_features(row: dict, device_code: str) -> dict:
    features = {}

    if device_code == "CHP1":
        features.update({
            "freq_chp1": row.get("CHP1_Com.电机频率", 0),
            "freq_chp2": 0,
            "run_flag_chp1": 1 if (row.get("CHP1_Com.电机功率", 0) or 0) > 0 else 0,
            "run_flag_chp2": 0,
            "ft_ch": row.get("db_sensors_FT_CH_1.PV", 0),
            "te_chs": row.get("db_sensors_TE_CHS_1.PV", 0),
            "te_chr": row.get("db_sensors_TE_CHR_1.PV", 0),
            "pt_chs": row.get("db_sensors_PT_CHS_1.PV", 0),
            "pt_chr": row.get("db_sensors_PT_CHR_1.PV", 0),
        })
    elif device_code == "CHP2":
        features.update({
            "freq_chp1": 0,
            "freq_chp2": row.get("CHP2_Com.电机频率", 0),
            "run_flag_chp1": 0,
            "run_flag_chp2": 1 if (row.get("CHP2_Com.电机功率", 0) or 0) > 0 else 0,
            "ft_ch": row.get("db_sensors_FT_CH_1.PV", 0),
            "te_chs": row.get("db_sensors_TE_CHS_1.PV", 0),
            "te_chr": row.get("db_sensors_TE_CHR_1.PV", 0),
            "pt_chs": row.get("db_sensors_PT_CHS_1.PV", 0),
            "pt_chr": row.get("db_sensors_PT_CHR_1.PV", 0),
        })
    elif device_code == "CWP1":
        features.update({
            "freq_cwp1": row.get("CWP1_Com.电机频率", 0),
            "freq_cwp2": 0,
            "run_flag_cwp1": 1 if (row.get("CWP1_Com.电机功率", 0) or 0) > 0 else 0,
            "run_flag_cwp2": 0,
            "ft_cw": row.get("db_sensors_FT_CW_1.PV", 0),
            "te_cws": row.get("db_sensors_TE_CWS_1.PV", 0),
            "te_cwr": row.get("db_sensors_TE_CWR_1.PV", 0),
            "pt_cws": row.get("db_sensors_PT_CWS_1.PV", 0),
            "pt_cwr": row.get("db_sensors_PT_CWR_1.PV", 0),
        })
    elif device_code == "CWP2":
        features.update({
            "freq_cwp1": 0,
            "freq_cwp2": row.get("CWP2_Com.电机频率", 0),
            "run_flag_cwp1": 0,
            "run_flag_cwp2": 1 if (row.get("CWP2_Com.电机功率", 0) or 0) > 0 else 0,
            "ft_cw": row.get("db_sensors_FT_CW_1.PV", 0),
            "te_cws": row.get("db_sensors_TE_CWS_1.PV", 0),
            "te_cwr": row.get("db_sensors_TE_CWR_1.PV", 0),
            "pt_cws": row.get("db_sensors_PT_CWS_1.PV", 0),
            "pt_cwr": row.get("db_sensors_PT_CWR_1.PV", 0),
        })
    elif device_code == "CT1":
        features.update({
            "freq_ct1": row.get("CT1_Com.电机频率", 0),
            "freq_ct2": 0,
            "run_flag_ct1": 1 if (row.get("CT1_Com.电机功率", 0) or 0) > 0 else 0,
            "run_flag_ct2": 0,
            "run_count_ct": 1,
            "te_cws": row.get("db_sensors_TE_CWS_1.PV", 0),
            "te_cwr": row.get("db_sensors_TE_CWR_1.PV", 0),
            "ft_cw": row.get("db_sensors_FT_CW_1.PV", 0),
            "te_out": row.get("db_sensors_TE_OUT.PV", 0),
            "ht_out": row.get("db_sensors_HT_OUT.PV", 0),
        })
    elif device_code == "CT2":
        features.update({
            "freq_ct1": 0,
            "freq_ct2": row.get("CT2_Com.电机频率", 0),
            "run_flag_ct1": 0,
            "run_flag_ct2": 1 if (row.get("CT2_Com.电机功率", 0) or 0) > 0 else 0,
            "run_count_ct": 1,
            "te_cws": row.get("db_sensors_TE_CWS_1.PV", 0),
            "te_cwr": row.get("db_sensors_TE_CWR_1.PV", 0),
            "ft_cw": row.get("db_sensors_FT_CW_1.PV", 0),
            "te_out": row.get("db_sensors_TE_OUT.PV", 0),
            "ht_out": row.get("db_sensors_HT_OUT.PV", 0),
        })
    elif device_code == "MC1":
        features.update({
            "run_status_mc1": row.get("db_CLR_io_MediaCom1.机组当前运行状态", 0),
            "freq_mc1": row.get("db_CLR_io_MediaCom1.频率反馈", 0),
            "guide_vane_mc1": row.get("db_CLR_io_MediaCom1.导叶开度反馈", 0),
            "te_chs": row.get("db_sensors_TE_CHS_1.PV", 0),
            "te_chr": row.get("db_sensors_TE_CHR_1.PV", 0),
            "te_cws": row.get("db_sensors_TE_CWS_1.PV", 0),
            "te_cwr": row.get("db_sensors_TE_CWR_1.PV", 0),
            "ft_ch": row.get("db_sensors_FT_CH_1.PV", 0),
            "ft_cw": row.get("db_sensors_FT_CW_1.PV", 0),
            "q_chw": _plr_proxy(row) * 1600.0,
            "plr_proxy": _plr_proxy(row),
            "run_flag_mc1": 1,
            "run_flag_mc2": 0,
            "chiller_run_count": 1,
        })
    elif device_code == "MC2":
        features.update({
            "run_status_mc2": row.get("db_CLR_io_MediaCom2.机组当前运行状态", 0),
            "freq_mc2": row.get("db_CLR_io_MediaCom2.频率反馈", 0),
            "guide_vane_mc2": row.get("db_CLR_io_MediaCom2.导叶开度反馈", 0),
            "te_chs": row.get("db_sensors_TE_CHS_1.PV", 0),
            "te_chr": row.get("db_sensors_TE_CHR_1.PV", 0),
            "te_cws": row.get("db_sensors_TE_CWS_1.PV", 0),
            "te_cwr": row.get("db_sensors_TE_CWR_1.PV", 0),
            "ft_ch": row.get("db_sensors_FT_CH_1.PV", 0),
            "ft_cw": row.get("db_sensors_FT_CW_1.PV", 0),
            "q_chw": _plr_proxy(row) * 1600.0,
            "plr_proxy": _plr_proxy(row),
            "run_flag_mc1": 0,
            "run_flag_mc2": 1,
            "chiller_run_count": 1,
        })
    else:
        raise KeyError(f"未知设备: {device_code}")

    return features


def build_display_feature_frame(df: pd.DataFrame, device_code: str) -> pd.DataFrame:
    records = [build_display_features(row, device_code) for row in df.to_dict(orient="records")]
    return pd.DataFrame(records)


def build_group_feature_frame(df: pd.DataFrame, device_type: str) -> pd.DataFrame:
    if device_type == "chp":
        return generate_features_chp(df)
    if device_type == "cwp":
        return generate_features_cwp(df)
    if device_type == "ct":
        return generate_features_ct(df)
    if device_type == "chiller":
        return generate_features_chiller(df)
    raise KeyError(f"未知设备类型: {device_type}")


def build_device_share_series(df: pd.DataFrame, device_code: str) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=float)

    if device_code.startswith("CHP"):
        f1 = pd.to_numeric(df.get("CHP1_Com.电机频率", 0), errors="coerce").fillna(0.0)
        f2 = pd.to_numeric(df.get("CHP2_Com.电机频率", 0), errors="coerce").fillna(0.0)
        r1 = pd.to_numeric(df.get("run_flag_chp1", (f1 > 0).astype(int)), errors="coerce").fillna(0.0)
        r2 = pd.to_numeric(df.get("run_flag_chp2", (f2 > 0).astype(int)), errors="coerce").fillna(0.0)
        w1 = (f1.clip(lower=0.0) ** 3) * r1
        w2 = (f2.clip(lower=0.0) ** 3) * r2
        total = w1 + w2
        return _safe_divide(w1, total) if device_code == "CHP1" else _safe_divide(w2, total)

    if device_code.startswith("CWP"):
        f1 = pd.to_numeric(df.get("CWP1_Com.电机频率", 0), errors="coerce").fillna(0.0)
        f2 = pd.to_numeric(df.get("CWP2_Com.电机频率", 0), errors="coerce").fillna(0.0)
        r1 = pd.to_numeric(df.get("run_flag_cwp1", (f1 > 0).astype(int)), errors="coerce").fillna(0.0)
        r2 = pd.to_numeric(df.get("run_flag_cwp2", (f2 > 0).astype(int)), errors="coerce").fillna(0.0)
        w1 = (f1.clip(lower=0.0) ** 3) * r1
        w2 = (f2.clip(lower=0.0) ** 3) * r2
        total = w1 + w2
        return _safe_divide(w1, total) if device_code == "CWP1" else _safe_divide(w2, total)

    if device_code.startswith("CT"):
        f1 = pd.to_numeric(df.get("CT1_Com.电机频率", 0), errors="coerce").fillna(0.0)
        f2 = pd.to_numeric(df.get("CT2_Com.电机频率", 0), errors="coerce").fillna(0.0)
        r1 = pd.to_numeric(df.get("run_flag_ct1", (f1 > 0).astype(int)), errors="coerce").fillna(0.0)
        r2 = pd.to_numeric(df.get("run_flag_ct2", (f2 > 0).astype(int)), errors="coerce").fillna(0.0)
        w1 = (f1.clip(lower=0.0) ** 3) * r1
        w2 = (f2.clip(lower=0.0) ** 3) * r2
        total = w1 + w2
        return _safe_divide(w1, total) if device_code == "CT1" else _safe_divide(w2, total)

    if device_code.startswith("MC"):
        f1 = pd.to_numeric(df.get("db_CLR_io_MediaCom1.频率反馈", 0), errors="coerce").fillna(0.0)
        f2 = pd.to_numeric(df.get("db_CLR_io_MediaCom2.频率反馈", 0), errors="coerce").fillna(0.0)
        gv1 = pd.to_numeric(df.get("db_CLR_io_MediaCom1.导叶开度反馈", 0), errors="coerce").fillna(0.0)
        gv2 = pd.to_numeric(df.get("db_CLR_io_MediaCom2.导叶开度反馈", 0), errors="coerce").fillna(0.0)
        r1 = pd.to_numeric(df.get("run_flag_mc1", ((f1 > 0) | (gv1 > 0)).astype(int)), errors="coerce").fillna(0.0)
        r2 = pd.to_numeric(df.get("run_flag_mc2", ((f2 > 0) | (gv2 > 0)).astype(int)), errors="coerce").fillna(0.0)
        w1 = f1.clip(lower=0.0) * gv1.clip(lower=0.0) * r1
        w2 = f2.clip(lower=0.0) * gv2.clip(lower=0.0) * r2
        fallback_total = r1 + r2
        total = (w1 + w2).where((w1 + w2) > 0, fallback_total)
        w1 = w1.where((w1 + w2) > 0, r1)
        w2 = w2.where((w1 + w2) > 0, r2)
        return _safe_divide(w1, total) if device_code == "MC1" else _safe_divide(w2, total)

    raise KeyError(f"未知设备: {device_code}")


def build_predict_features(row: dict, device_code: str) -> dict:
    return build_display_features(row, device_code)


def build_predict_feature_frame(df: pd.DataFrame, device_code: str) -> pd.DataFrame:
    return build_display_feature_frame(df, device_code)
