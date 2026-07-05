"""
在线推理模块 - 灰箱模型预测器
机理基线 + LightGBM 残差 + 适用域检查 + 状态判定
"""
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from common.logger import setup_logger
from physics_baseline.pump_baseline import predict_pump_baseline
from physics_baseline.ct_baseline import predict_ct_baseline
from physics_baseline.chiller_baseline import predict_chiller_baseline, predict_chiller_cop

logger = setup_logger("predictor")


class GrayboxPredictor:
    """灰箱模型统一预测器"""

    def __init__(self, model_dir: str = "./model_files"):
        self.model_dir = Path(model_dir)
        self.predictors = {}
        self._load_all()

    def _load_all(self):
        """加载所有设备类别的模型"""
        for device_type in ["chp", "cwp", "ct", "chiller"]:
            try:
                self.predictors[device_type] = self._load_device(device_type)
                logger.info("加载 %s 模型成功", device_type)
            except Exception as e:
                logger.warning("加载 %s 模型失败: %s", device_type, e)

    def _load_device(self, device_type: str) -> dict:
        """加载单个设备类别的模型和配置"""
        base = self.model_dir

        # 残差模型
        model_path = base / f"{device_type}_residual_model.txt"
        model = lgb.Booster(model_file=str(model_path)) if model_path.exists() else None

        # 训练域配置
        domain_path = base / f"{device_type}_training_domain.json"
        domain = {}
        if domain_path.exists():
            with open(domain_path, "r") as f:
                domain = json.load(f)

        # 模型元信息
        meta_path = base / f"{device_type}_model_meta.json"
        meta = {}
        if meta_path.exists():
            with open(meta_path, "r") as f:
                meta = json.load(f)

        # 机理参数
        phy_path = base / "baselines" / f"{device_type}_physics_params.json"
        phy_params = {}
        if phy_path.exists():
            with open(phy_path, "r") as f:
                phy_params = json.load(f)

        # 冷机机理模型对象
        phy_model = None
        phy_model_path = base / "baselines" / f"{device_type}_physics_model.pkl"
        if phy_model_path.exists():
            phy_model = joblib.load(phy_model_path)

        return {
            "model": model,
            "domain": domain,
            "meta": meta,
            "phy_params": phy_params.get("params", phy_params.get("coefficients", {})),
            "phy_model": phy_model,
            "feature_cols": meta.get("feature_cols", []),
        }

    def check_domain(self, df: pd.DataFrame, device_type: str) -> pd.Series:
        """适用域检查 - 返回每行是否在训练域内"""
        pred = self.predictors.get(device_type)
        if not pred or not pred["domain"]:
            return pd.Series(True, index=df.index)

        domain = pred["domain"]
        in_domain = pd.Series(True, index=df.index)

        for col, bounds in domain.items():
            if col in df.columns:
                col_in = (df[col] >= bounds["min"]) & (df[col] <= bounds["max"])
                in_domain = in_domain & col_in.fillna(False)

        return in_domain

    def predict(self, df: pd.DataFrame, device_type: str) -> pd.DataFrame:
        """
        执行灰箱预测

        返回 DataFrame 包含:
            y_phy, y_residual, y_predict, in_domain, status
        """
        pred = self.predictors.get(device_type)
        if not pred or pred["model"] is None:
            logger.error("设备 %s 模型未加载", device_type)
            return pd.DataFrame()

        # 适用域检查
        in_domain = self.check_domain(df, device_type)

        # 机理基线
        y_phy = self._predict_physics(df, device_type)

        # 残差修正 - 补齐缺失特征列为0
        feature_cols = pred["feature_cols"]
        X = df.reindex(columns=feature_cols, fill_value=0).fillna(0).values
        y_residual = pred["model"].predict(X)

        # 最终预测
        y_predict = y_phy + y_residual

        # 非负约束
        y_predict = np.maximum(y_predict, 0)

        # 越界降级: 超出训练域时只使用机理基线
        y_predict_final = np.where(in_domain, y_predict, np.maximum(y_phy, 0))

        # 状态判定
        result = pd.DataFrame()
        result["y_phy"] = y_phy
        result["y_residual"] = y_residual
        result["y_predict"] = y_predict_final
        result["in_domain"] = in_domain

        return result

    def _predict_physics(self, df: pd.DataFrame, device_type: str) -> np.ndarray:
        """计算机理基线"""
        pred = self.predictors.get(device_type)
        params = pred["phy_params"]

        if device_type in ("chp", "cwp"):
            if device_type == "chp":
                freq_cols = ["freq_chp1", "freq_chp2"]
                run_cols = ["run_flag_chp1", "run_flag_chp2"]
            else:
                freq_cols = ["freq_cwp1", "freq_cwp2"]
                run_cols = ["run_flag_cwp1", "run_flag_cwp2"]
            return predict_pump_baseline(df, params, freq_cols, run_cols)

        elif device_type == "ct":
            return predict_ct_baseline(
                df, params,
                freq_cols=["freq_ct1", "freq_ct2"],
                run_flag_cols=["run_flag_ct1", "run_flag_ct2"],
            )

        elif device_type == "chiller":
            if pred["phy_model"] is not None:
                return predict_chiller_baseline(df, pred["phy_model"])
            return np.zeros(len(df))

        return np.zeros(len(df))


def compute_anomaly_status(
    y_actual: np.ndarray,
    y_predict: np.ndarray,
    light_threshold: float = 0.15,
    severe_threshold: float = 0.30,
) -> list[str]:
    """
    计算异常状态
    返回每行的状态: normal / warning / anomaly
    """
    rel_error = np.abs(y_actual - y_predict) / np.maximum(np.abs(y_actual), 1e-6)
    statuses = []
    for err in rel_error:
        if err >= severe_threshold:
            statuses.append("anomaly")
        elif err >= light_threshold:
            statuses.append("warning")
        else:
            statuses.append("normal")
    return statuses
