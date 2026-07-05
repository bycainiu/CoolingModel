"""
DWD 层 - 数据清洗流水线
将 point_data 原始宽表转为可建模的清洗表
"""
import numpy as np
import pandas as pd

from common.config import get_config
from common.logger import setup_logger

logger = setup_logger("dwd")


def parse_time_point(df: pd.DataFrame) -> pd.DataFrame:
    """时间字段标准化：转时间戳、去重、排序"""
    df = df.copy()
    df["time_point"] = pd.to_datetime(df["time_point"], errors="coerce")

    before = len(df)
    df = df.dropna(subset=["time_point"])
    dropped = before - len(df)
    if dropped > 0:
        logger.warning("时间解析失败丢弃 %d 行", dropped)

    df = df.drop_duplicates(subset=["time_point"], keep="last")
    df = df.sort_values("time_point").reset_index(drop=True)
    df = df.set_index("time_point")

    logger.info("时间标准化完成: %d 行", len(df))
    return df


def resample_minute(df: pd.DataFrame) -> pd.DataFrame:
    """统一重采样到1分钟粒度"""
    cfg = get_config()["cleaning"]

    # 区分数值列
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # 数值列取均值
    resampled = df[numeric_cols].resample(cfg["resample_freq"]).mean()

    logger.info("重采样到 %s: %d 行", cfg["resample_freq"], len(resampled))
    return resampled


def check_range(df: pd.DataFrame, ranges: dict) -> pd.DataFrame:
    """量程越界检查，超出范围的值设为 NaN"""
    df = df.copy()
    total_replaced = 0

    for col, (lo, hi) in ranges.items():
        if col not in df.columns:
            continue
        mask = (df[col] < lo) | (df[col] > hi)
        count = mask.sum()
        if count > 0:
            df.loc[mask, col] = np.nan
            total_replaced += count
            logger.debug("量程越界 %s: %d 个点", col, count)

    logger.info("量程检查完成: 共替换 %d 个越界值", total_replaced)
    return df


def detect_stale_signals(df: pd.DataFrame, duration_min: int = 30) -> pd.DataFrame:
    """常值卡死检测：连续N分钟不变的数值列标记为NaN"""
    df = df.copy()
    freq = pd.infer_freq(df.index) or "min"
    window = duration_min
    total_stale = 0

    numeric_cols = df.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        # 标准差为0表示常值
        rolling_std = df[col].rolling(window=window, min_periods=window).std()
        mask = rolling_std == 0
        count = mask.sum()
        if count > 0:
            df.loc[mask, col] = np.nan
            total_stale += count
            logger.debug("常值卡死 %s: %d 个点", col, count)

    logger.info("常值卡死检测完成: 共标记 %d 个点", total_stale)
    return df


def fill_missing(df: pd.DataFrame, max_gap: int = 3) -> pd.DataFrame:
    """缺失值处理"""
    df = df.copy()

    # 短缺失线性插值
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].interpolate(method="linear", limit=max_gap)

    # 关键标签列仍有空值的行整行丢弃
    label_cols = [c for c in df.columns if "功率" in c and "电机功率" in c]
    if label_cols:
        before = len(df)
        df = df.dropna(subset=label_cols, how="all")
        logger.info("关键标签缺失丢弃 %d 行", before - len(df))

    logger.info("缺失值处理完成: 剩余 %d 行", len(df))
    return df


def detect_run_status(df: pd.DataFrame) -> pd.DataFrame:
    """运行状态识别 - 泵/塔用功率判断，冷机用状态码判断"""
    cfg = get_config()["run_detect"]
    df = df.copy()

    # 冷冻泵运行标志 - 用电机功率判断（频率列数据质量差）
    pump_thresh_power = cfg["pump_power_threshold"]
    df["run_flag_chp1"] = (df.get("CHP1_Com.电机功率", 0).fillna(0) > pump_thresh_power).astype(int)
    df["run_flag_chp2"] = (df.get("CHP2_Com.电机功率", 0).fillna(0) > pump_thresh_power).astype(int)
    df["run_count_chp"] = df["run_flag_chp1"] + df["run_flag_chp2"]

    # 冷却泵运行标志 - 用电机功率判断
    df["run_flag_cwp1"] = (df.get("CWP1_Com.电机功率", 0).fillna(0) > pump_thresh_power).astype(int)
    df["run_flag_cwp2"] = (df.get("CWP2_Com.电机功率", 0).fillna(0) > pump_thresh_power).astype(int)
    df["run_count_cwp"] = df["run_flag_cwp1"] + df["run_flag_cwp2"]

    # 冷却塔运行标志 - 用电机功率判断
    df["run_flag_ct1"] = (df.get("CT1_Com.电机功率", 0).fillna(0) > pump_thresh_power).astype(int)
    df["run_flag_ct2"] = (df.get("CT2_Com.电机功率", 0).fillna(0) > pump_thresh_power).astype(int)
    df["run_count_ct"] = df["run_flag_ct1"] + df["run_flag_ct2"]

    # 冷机运行标志 - 状态码 2.0=运行（实测值: 0=停, 2=运行, 4=其他）
    df["run_flag_mc1"] = (
        df.get("db_CLR_io_MediaCom1.机组当前运行状态", 0).fillna(0) >= 1.5
    ).astype(int)
    df["run_flag_mc2"] = (
        df.get("db_CLR_io_MediaCom2.机组当前运行状态", 0).fillna(0) >= 1.5
    ).astype(int)
    df["run_count_mc"] = df["run_flag_mc1"] + df["run_flag_mc2"]

    logger.info("运行状态识别完成")
    logger.info("CHP 运行: %s", df["run_count_chp"].value_counts().to_dict())
    logger.info("CWP 运行: %s", df["run_count_cwp"].value_counts().to_dict())
    logger.info("CT  运行: %s", df["run_count_ct"].value_counts().to_dict())
    logger.info("MC  运行: %s", df["run_count_mc"].value_counts().to_dict())
    return df


def remove_transient(df: pd.DataFrame) -> pd.DataFrame:
    """剔除启停切换段"""
    cfg = get_config()["cleaning"]
    startup_delay = cfg["startup_delay_min"]
    shutdown_buffer = cfg["shutdown_buffer_min"]

    df = df.copy()
    before = len(df)

    # 对每组运行标志做启停段剔除
    run_flags = [
        "run_flag_chp1", "run_flag_chp2",
        "run_flag_cwp1", "run_flag_cwp2",
        "run_flag_ct1", "run_flag_ct2",
        "run_flag_mc1", "run_flag_mc2",
    ]

    drop_mask = pd.Series(False, index=df.index)

    for flag in run_flags:
        if flag not in df.columns:
            continue
        series = df[flag]

        # 检测启动点（0->1跳变）
        startup = (series.diff() == 1)
        # 启动后 startup_delay 分钟内剔除
        for idx in startup[startup].index:
            end = idx + pd.Timedelta(minutes=startup_delay)
            drop_mask.loc[idx:end] = True

        # 检测停机点（1->0跳变）
        shutdown = (series.diff() == -1)
        # 停机前后 shutdown_buffer 分钟内剔除
        for idx in shutdown[shutdown].index:
            start = idx - pd.Timedelta(minutes=shutdown_buffer)
            end = idx + pd.Timedelta(minutes=shutdown_buffer)
            drop_mask.loc[start:end] = True

    df = df[~drop_mask].copy()
    logger.info("启停切换段剔除: %d -> %d 行 (去除 %d)", before, len(df), before - len(df))
    return df


def generate_quality_report(df: pd.DataFrame) -> dict:
    """生成数据质量报告"""
    report = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "null_pct": (df.isnull().sum() / len(df) * 100).to_dict(),
        "numeric_stats": df.describe().to_dict(),
    }

    # 运行模式统计
    for col in ["run_count_chp", "run_count_cwp", "run_count_ct", "run_count_mc"]:
        if col in df.columns:
            report[f"{col}_dist"] = df[col].value_counts().to_dict()

    return report


def run_cleaning_pipeline(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    执行完整清洗流水线
    返回: (清洗后的DataFrame, 数据质量报告)
    """
    logger.info("=" * 50)
    logger.info("开始数据清洗流水线")
    logger.info("输入: %d 行, %d 列", len(df), len(df.columns))

    # 1. 时间标准化
    df = parse_time_point(df)

    # 2. 重采样
    df = resample_minute(df)

    # 3. 量程检查（频率原始值范围 0-600，功率非负，温度 -20~100）
    range_checks = {
        "CHP1_Com.电机频率": (0, 600),
        "CHP2_Com.电机频率": (0, 600),
        "CWP1_Com.电机频率": (0, 600),
        "CWP2_Com.电机频率": (0, 600),
        "CT1_Com.电机频率": (0, 600),
        "CT2_Com.电机频率": (0, 600),
    }
    df = check_range(df, range_checks)

    # 4. 常值卡死检测
    cfg = get_config()["cleaning"]
    df = detect_stale_signals(df, duration_min=cfg["stale_duration_min"])

    # 5. 缺失值处理
    df = fill_missing(df, max_gap=cfg["max_gap_fill"])

    # 6. 运行状态识别
    df = detect_run_status(df)

    # 7. 启停切换段剔除
    df = remove_transient(df)

    # 8. 重置索引
    df = df.reset_index()

    # 9. 质量报告
    report = generate_quality_report(df)

    logger.info("清洗完成: %d 行, %d 列", len(df), len(df.columns))
    logger.info("=" * 50)

    return df, report
