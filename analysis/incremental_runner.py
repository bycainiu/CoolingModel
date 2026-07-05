"""
单设备 5 分钟增量分析执行器
"""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

import pandas as pd

from analysis.device_registry import get_device_config, list_devices
from analysis.result_store import ResultStore
from analysis.single_device_features import (
    build_device_share_series,
    build_display_feature_frame,
    build_group_feature_frame,
    build_single_device_record,
)
from data_pipeline.dwd.cleaner import detect_run_status
from data_pipeline.ods.loader import load_point_data_by_timerange
from models.infer.predictor import GrayboxPredictor


class IncrementalRunner:
    BOOTSTRAP_LIMIT = 5000

    def __init__(self, loader=None, predictor=None, store=None):
        self.root_dir = Path(__file__).resolve().parents[1]
        self.loader = loader or load_point_data_by_timerange
        self.predictor = predictor or GrayboxPredictor(model_dir=str(self.root_dir / "model_files"))
        self.store = store or ResultStore()

    def _last_time_point(self):
        latest = self.store.latest_per_device()
        if latest.empty or "time_point" not in latest.columns:
            return None
        return str(pd.to_datetime(latest["time_point"]).max())

    def _prepare_raw(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        if raw_df is None or raw_df.empty:
            return pd.DataFrame()
        df = raw_df.copy()
        df["time_point"] = pd.to_datetime(df["time_point"], errors="coerce")
        df = df.dropna(subset=["time_point"]).drop_duplicates(subset=["time_point"], keep="last")
        df = df.sort_values("time_point").reset_index(drop=True)
        df = detect_run_status(df)
        return df

    def _load_incremental_source(self, start: str, end: str) -> pd.DataFrame:
        try:
            return self.loader(start, end)
        except Exception:
            parquet_path = self.root_dir / "data" / "dwd_point_data.parquet"
            if not parquet_path.exists():
                raise
            df = pd.read_parquet(parquet_path)
            if "time_point" not in df.columns:
                return pd.DataFrame()
            time_col = pd.to_datetime(df["time_point"], errors="coerce")
            mask = (time_col >= pd.to_datetime(start)) & (time_col <= pd.to_datetime(end))
            return df.loc[mask].copy()

    def run(self) -> int:
        start = self._last_time_point()
        end = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        is_bootstrap = start is None
        if start is None:
            start = "1970-01-01 00:00:00"
        raw_df = self._load_incremental_source(start, end)
        prepared = self._prepare_raw(raw_df)
        if prepared.empty:
            return 0
        if is_bootstrap:
            prepared = prepared.tail(self.BOOTSTRAP_LIMIT).reset_index(drop=True)

        prediction_frames = {}
        for device_type in ["chp", "cwp", "ct", "chiller"]:
            group_df = build_group_feature_frame(prepared, device_type)
            if group_df.empty:
                prediction_frames[device_type] = pd.DataFrame(columns=["time_point", "y_phy", "y_residual", "y_predict", "in_domain"])
                continue
            pred_df = self.predictor.predict(group_df.drop(columns=["time_point"], errors="ignore"), device_type)
            pred_df = pred_df.copy()
            pred_df["time_point"] = pd.to_datetime(group_df["time_point"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S")
            prediction_frames[device_type] = pred_df

        results = []
        raw_records = prepared.to_dict(orient="records")
        for device in list_devices():
            device_code = device["device_code"]
            device_type = get_device_config(device_code)["device_type"]
            base_records = [build_single_device_record(row, device_code) for row in raw_records]
            display_feature_df = build_display_feature_frame(prepared, device_code)
            share_series = build_device_share_series(prepared, device_code).reset_index(drop=True)
            pred_frame = prediction_frames.get(device_type, pd.DataFrame()).copy()
            pred_map = {}
            if not pred_frame.empty:
                pred_map = {
                    row["time_point"]: row
                    for _, row in pred_frame.iterrows()
                    if pd.notna(row.get("time_point"))
                }

            for idx, base in enumerate(base_records):
                feature_dict = display_feature_df.iloc[idx].to_dict()
                share = float(share_series.iloc[idx]) if idx < len(share_series) else 0.0
                pred = pred_map.get(str(pd.to_datetime(base["time_point"]).strftime("%Y-%m-%d %H:%M:%S")))
                base["feature_json"] = json.dumps(feature_dict, ensure_ascii=False)
                if pred is None:
                    base["y_physics"] = 0.0 if share == 0 else None
                    base["y_residual"] = 0.0 if share == 0 else None
                    base["y_predict"] = 0.0 if share == 0 else None
                    base["in_domain"] = None
                else:
                    base["y_physics"] = None if pd.isna(pred["y_phy"]) else float(pred["y_phy"]) * share
                    base["y_residual"] = None if pd.isna(pred["y_residual"]) else float(pred["y_residual"]) * share
                    base["y_predict"] = None if pd.isna(pred["y_predict"]) else float(pred["y_predict"]) * share
                    base["in_domain"] = None if pd.isna(pred["in_domain"]) else bool(pred["in_domain"])
                actual = base.get("y_actual")
                predict = base.get("y_predict")
                if actual is None or predict is None:
                    base["rel_error"] = None
                else:
                    actual_abs = abs(float(actual))
                    if actual_abs < 1e-6 and abs(float(predict)) < 1e-6:
                        base["rel_error"] = 0.0
                    elif actual_abs < 1e-6:
                        base["rel_error"] = None
                    else:
                        base["rel_error"] = float(abs(float(actual) - float(predict)) / actual_abs)
                base["y_realtime"] = base.get("y_actual")
                results.append(base)

        result_df = pd.DataFrame(results)
        self.store.upsert(result_df)
        return len(result_df)
