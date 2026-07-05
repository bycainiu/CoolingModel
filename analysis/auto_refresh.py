"""
单设备分析自动刷新
"""
from __future__ import annotations

import asyncio
from contextlib import suppress
from datetime import datetime
from typing import Callable

import pandas as pd

from analysis.incremental_runner import IncrementalRunner
from analysis.result_store import ResultStore
from data_pipeline.ods.loader import load_point_data_by_timerange
from common.logger import setup_logger

logger = setup_logger("auto_refresh")


def _to_timestamp(value) -> pd.Timestamp | None:
    if value is None:
        return None
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        return None
    return ts


class SingleDeviceAutoRefresh:
    def __init__(
        self,
        runner=None,
        result_store=None,
        get_result_latest_time: Callable[[], str | None] | None = None,
        get_source_latest_time: Callable[[], str | None] | None = None,
        interval_seconds: int = 60,
    ):
        self.runner = runner or IncrementalRunner()
        self.result_store = result_store or ResultStore()
        self.get_result_latest_time = get_result_latest_time or self._get_result_latest_time
        self.get_source_latest_time = get_source_latest_time or self._get_source_latest_time
        self.interval_seconds = interval_seconds
        self._task: asyncio.Task | None = None
        self._stop_event: asyncio.Event | None = None

    def _get_result_latest_time(self) -> str | None:
        latest = self.result_store.latest_per_device()
        if latest.empty or "time_point" not in latest.columns:
            return None
        ts = pd.to_datetime(latest["time_point"], errors="coerce").max()
        if pd.isna(ts):
            return None
        return ts.strftime("%Y-%m-%d %H:%M:%S")

    def _get_source_latest_time(self) -> str | None:
        end = datetime.now()
        start = end - pd.Timedelta(hours=24)
        df = load_point_data_by_timerange(
            start.strftime("%Y-%m-%d %H:%M:%S"),
            end.strftime("%Y-%m-%d %H:%M:%S"),
        )
        if df.empty or "time_point" not in df.columns:
            return None
        ts = pd.to_datetime(df["time_point"], errors="coerce").max()
        if pd.isna(ts):
            return None
        return ts.strftime("%Y-%m-%d %H:%M:%S")

    def refresh_once(self) -> bool:
        source_latest = _to_timestamp(self.get_source_latest_time())
        if source_latest is None:
            logger.info("自动刷新跳过: 未读取到新的 point_data 时间点")
            return False

        result_latest = _to_timestamp(self.get_result_latest_time())
        if result_latest is not None and source_latest <= result_latest:
            logger.info("自动刷新跳过: 结果已追平到 %s", result_latest.strftime("%Y-%m-%d %H:%M:%S"))
            return False

        count = self.runner.run()
        logger.info(
            "自动刷新完成: source=%s result=%s 写入=%s",
            source_latest.strftime("%Y-%m-%d %H:%M:%S"),
            result_latest.strftime("%Y-%m-%d %H:%M:%S") if result_latest is not None else "None",
            count,
        )
        return True

    async def _loop(self):
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            try:
                self.refresh_once()
            except Exception as exc:
                logger.exception("自动刷新执行失败: %s", exc)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.interval_seconds)
            except asyncio.TimeoutError:
                continue

    def start(self):
        if self._task and not self._task.done():
            return self._task
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(self._loop(), name="single-device-auto-refresh")
        return self._task

    async def stop(self):
        if self._stop_event is not None:
            self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
        self._task = None
        self._stop_event = None
