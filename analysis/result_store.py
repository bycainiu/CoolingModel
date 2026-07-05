"""
单设备分析结果存储
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


class ResultStore:
    def __init__(self, base_dir: str | Path = None, filename: str = "device_analysis_5min.parquet"):
        self.base_dir = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parents[1] / "data"
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.base_dir / filename

    def load_all(self) -> pd.DataFrame:
        if not self.path.exists():
            return pd.DataFrame()
        return pd.read_parquet(self.path)

    def upsert(self, df: pd.DataFrame) -> None:
        if df is None or df.empty:
            return
        incoming = df.copy()
        if "time_point" in incoming.columns:
            incoming["time_point"] = pd.to_datetime(incoming["time_point"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S")
        current = self.load_all()
        if "time_point" in current.columns:
            current["time_point"] = pd.to_datetime(current["time_point"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S")
        merged = pd.concat([current, incoming], ignore_index=True)
        dedup_keys = [col for col in ("time_point", "device_code", "metric_type") if col in merged.columns]
        if dedup_keys:
            merged = merged.drop_duplicates(subset=dedup_keys, keep="last")
        merged.to_parquet(self.path, index=False)

    def latest_per_device(self) -> pd.DataFrame:
        df = self.load_all()
        if df.empty:
            return df
        ranked = df.sort_values(["device_code", "time_point"]).groupby("device_code", as_index=False).tail(1)
        return ranked.reset_index(drop=True)

    def get_device_records(self, device_code: str, limit: int = 200) -> pd.DataFrame:
        df = self.load_all()
        if df.empty:
            return df
        result = df[df["device_code"] == device_code].sort_values("time_point").tail(limit)
        return result.reset_index(drop=True)
