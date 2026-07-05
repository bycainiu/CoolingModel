"""
FastAPI 推理服务
提供在线预测、模型总览、模型详情、模拟计算接口
"""
from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from common.config import get_config
from common.logger import setup_logger
from models.infer.predictor import GrayboxPredictor, compute_anomaly_status
from analysis.auto_refresh import SingleDeviceAutoRefresh
from analysis.device_registry import list_devices, get_device_config
from analysis.result_store import ResultStore

logger = setup_logger("api")

predictor: Optional[GrayboxPredictor] = None
result_store = ResultStore()
auto_refresh: Optional[SingleDeviceAutoRefresh] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor, auto_refresh
    predictor = GrayboxPredictor(model_dir="./model_files")
    auto_refresh = SingleDeviceAutoRefresh(result_store=result_store, interval_seconds=60)
    auto_refresh.start()
    logger.info("推理服务启动完成")
    try:
        yield
    finally:
        if auto_refresh is not None:
            await auto_refresh.stop()

app = FastAPI(
    title=get_config()["api"]["title"],
    version=get_config()["api"]["version"],
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 设备配置：散点图x轴特征 / 模拟输入参数
DEVICE_CONFIG = {
    "chp": {
        "table": "features_chp",
        "x_features": [{"key": "freq_chp1", "label": "电机频率", "label_en": "FREQ_CHWP"}],
        "y_feature": "power_chp_total",
        "y_label": "总功率(kW)",
        "chart_title": "冷冻泵参数关联分析",
        "sim_inputs": [{"key": "freq_chp1", "label": "电机频率", "unit": "Hz", "desc": "CHWP运行频率"}],
        "output_label": "预测总功率",
        "output_unit": "kW",
    },
    "cwp": {
        "table": "features_cwp",
        "x_features": [{"key": "freq_cwp1", "label": "电机频率", "label_en": "FREQ_CWP"}],
        "y_feature": "power_cwp_total",
        "y_label": "总功率(kW)",
        "chart_title": "冷却泵参数关联分析",
        "sim_inputs": [{"key": "freq_cwp1", "label": "电机频率", "unit": "Hz", "desc": "CWP运行频率"}],
        "output_label": "预测总功率",
        "output_unit": "kW",
    },
    "ct": {
        "table": "features_ct",
        "x_features": [
            {"key": "run_count_ct", "label": "运行台数", "label_en": "NUM_CT"},
            {"key": "freq_ct1", "label": "风机频率", "label_en": "FREQ_CT"},
        ],
        "y_feature": "power_ct_total",
        "y_label": "总功率(kW)",
        "chart_title": "冷却塔参数关联分析",
        "sim_inputs": [
            {"key": "run_count_ct", "label": "运行台数", "unit": "台", "desc": "冷却塔运行数量"},
            {"key": "freq_ct1", "label": "风机频率", "unit": "Hz", "desc": "CT风机运行频率"},
        ],
        "output_label": "预测总功率",
        "output_unit": "kW",
    },
    "chiller": {
        "table": "features_chiller",
        "x_features": [
            {"key": "plr_proxy", "label": "部分负荷率", "label_en": "PLR"},
            {"key": "ft_ch", "label": "冷冻水流量", "label_en": "FLOW_CHW"},
            {"key": "delta_t_ch", "label": "供回水温差", "label_en": "DELTA_T"},
            {"key": "q_chw", "label": "制冷量", "label_en": "Q_CHW"},
        ],
        "y_feature": "power_chiller_total",
        "y_label": "功率(kW)",
        "chart_title": "冷机参数关联分析",
        "sim_inputs": [
            {"key": "plr_proxy", "label": "部分负荷率", "unit": "", "desc": "实际负荷/额定负荷"},
            {"key": "te_chs", "label": "冷冻水供水温度", "unit": "°C", "desc": "CHW供水温度"},
            {"key": "ft_ch", "label": "冷冻水流量", "unit": "m³/h", "desc": "CHW总流量"},
            {"key": "ft_cw", "label": "冷却水流量", "unit": "m³/h", "desc": "CW总流量"},
            {"key": "te_cwr", "label": "冷却水回水温度", "unit": "°C", "desc": "CW回水温度"},
        ],
        "output_label": "预测功率",
        "output_unit": "kW",
    },
}


def list_single_device_status():
    latest = result_store.latest_per_device()
    latest_map = {}
    if not latest.empty:
        latest_map = {row["device_code"]: row for _, row in latest.iterrows()}

    results = []
    for device in list_devices():
        row = latest_map.get(device["device_code"])
        item = device.copy()
        if row is not None:
            item["time_point"] = row.get("time_point")
            item["y_actual"] = None if pd.isna(row.get("y_actual")) else float(row.get("y_actual"))
            item["y_predict"] = None if pd.isna(row.get("y_predict")) else float(row.get("y_predict"))
            item["rel_error"] = None if pd.isna(row.get("rel_error")) else float(row.get("rel_error"))
            item["in_domain"] = None if pd.isna(row.get("in_domain")) else bool(row.get("in_domain"))
        results.append(item)
    return results

@app.get("/")
async def serve_frontend():
    """前端页面"""
    html_path = Path(__file__).parent.parent / "web" / "index.html"
    if html_path.exists():
        return FileResponse(html_path)
    return {"message": "前端文件未找到，请访问 /docs 查看API文档"}


# ===== Pydantic 模型 =====

class PredictRequest(BaseModel):
    device_type: str = Field(..., description="设备类别: chp/cwp/ct/chiller")
    features: dict = Field(..., description="输入特征键值对")


class SimulateRequest(BaseModel):
    device_type: str = Field(..., description="设备类别")
    features: dict = Field(..., description="模拟输入特征")
    y_actual: Optional[float] = Field(None, description="实际值（可选，用于计算误差）")


class BatchPredictRequest(BaseModel):
    device_type: str
    records: list[dict]


# ===== 接口 =====

@app.get("/api/models")
async def list_models():
    """模型总览 - 列出所有类别模型的指标和状态"""
    results = []
    for device_type in ["chp", "cwp", "ct", "chiller"]:
        pred = predictor.predictors.get(device_type)
        if not pred or not pred["meta"]:
            results.append({
                "device_type": device_type,
                "status": "unavailable",
            })
            continue

        meta = pred["meta"]
        metrics = meta.get("metrics", {}).get("test", {})
        rmse = metrics.get("rmse")
        mae = metrics.get("mae")
        mape = metrics.get("mape")
        mse = rmse ** 2 if rmse else None
        rrmse = round(rmse * mape / mae, 3) if rmse and mae and mape else None
        results.append({
            "device_type": device_type,
            "model_name": _device_name(device_type),
            "status": "active" if pred["model"] else "no_model",
            "sample_count": meta.get("num_samples", 0),
            "feature_count": meta.get("num_features", 0),
            "r2": metrics.get("r2"),
            "mse": mse,
            "mae": mae,
            "rmse": rmse,
            "mape": mape,
            "rrmse": rrmse,
        })

    return {"models": results}


@app.get("/api/devices")
async def list_single_devices():
    return {"devices": list_single_device_status()}


@app.get("/api/device-analysis/{device_code}")
async def get_device_analysis(device_code: str, limit: int = Query(200, ge=1, le=1000)):
    cfg = get_device_config(device_code)
    df = result_store.get_device_records(device_code, limit=limit)
    if df.empty:
        return {
            "device_code": device_code,
            "device_name": cfg["device_name"],
            "device_type": cfg["device_type"],
            "metric_type": cfg["metric_type"],
            "x_feature": cfg["default_x_feature"],
            "points": [],
            "realtime_point": None,
        }

    points = []
    for _, row in df.iterrows():
        points.append({
            "time_point": str(row.get("time_point")),
            "x_value": None if pd.isna(row.get("x_value")) else float(row.get("x_value")),
            "y_actual": None if pd.isna(row.get("y_actual")) else float(row.get("y_actual")),
            "y_predict": None if pd.isna(row.get("y_predict")) else float(row.get("y_predict")),
            "y_realtime": None if pd.isna(row.get("y_realtime")) else float(row.get("y_realtime")),
            "in_domain": None if pd.isna(row.get("in_domain")) else bool(row.get("in_domain")),
            "rel_error": None if pd.isna(row.get("rel_error")) else float(row.get("rel_error")),
        })
    realtime_point = points[-1] if points else None
    return {
        "device_code": device_code,
        "device_name": cfg["device_name"],
        "device_type": cfg["device_type"],
        "metric_type": cfg["metric_type"],
        "x_feature": cfg["default_x_feature"],
        "points": points,
        "realtime_point": realtime_point,
    }


@app.get("/api/device-realtime/{device_code}")
async def get_device_realtime(device_code: str):
    cfg = get_device_config(device_code)
    df = result_store.get_device_records(device_code, limit=1)
    if df.empty:
        return {
            "device_code": device_code,
            "device_name": cfg["device_name"],
            "device_type": cfg["device_type"],
            "metric_type": cfg["metric_type"],
            "record": None,
        }
    row = df.iloc[-1]
    return {
        "device_code": device_code,
        "device_name": cfg["device_name"],
        "device_type": cfg["device_type"],
        "metric_type": cfg["metric_type"],
        "record": {
            "time_point": str(row.get("time_point")),
            "x_feature": row.get("x_feature", cfg["default_x_feature"]),
            "x_value": None if pd.isna(row.get("x_value")) else float(row.get("x_value")),
            "y_actual": None if pd.isna(row.get("y_actual")) else float(row.get("y_actual")),
            "y_predict": None if pd.isna(row.get("y_predict")) else float(row.get("y_predict")),
            "y_realtime": None if pd.isna(row.get("y_realtime")) else float(row.get("y_realtime")),
            "y_physics": None if pd.isna(row.get("y_physics")) else float(row.get("y_physics")),
            "y_residual": None if pd.isna(row.get("y_residual")) else float(row.get("y_residual")),
            "rel_error": None if pd.isna(row.get("rel_error")) else float(row.get("rel_error")),
            "in_domain": None if pd.isna(row.get("in_domain")) else bool(row.get("in_domain")),
            "feature_json": json.loads(row.get("feature_json", "{}")) if row.get("feature_json") else {},
        },
    }


@app.get("/api/models/{device_type}")
async def model_detail(device_type: str):
    """模型详情 - 返回特征重要性、训练域、完整指标"""
    if device_type not in ["chp", "cwp", "ct", "chiller"]:
        raise HTTPException(400, f"无效设备类别: {device_type}")

    pred = predictor.predictors.get(device_type)
    if not pred:
        raise HTTPException(404, f"模型未加载: {device_type}")

    meta = pred["meta"]
    return {
        "device_type": device_type,
        "model_name": _device_name(device_type),
        "metrics": meta.get("metrics", {}),
        "feature_importance": meta.get("feature_importance", {}),
        "feature_cols": meta.get("feature_cols", []),
        "training_domain": pred["domain"],
        "sample_count": meta.get("num_samples", 0),
        "feature_count": meta.get("num_features", 0),
    }


@app.post("/api/predict")
async def predict_single(req: PredictRequest):
    """单条预测"""
    if req.device_type not in ["chp", "cwp", "ct", "chiller"]:
        raise HTTPException(400, f"无效设备类别: {req.device_type}")

    df = pd.DataFrame([req.features])
    result = predictor.predict(df, req.device_type)

    if result.empty:
        raise HTTPException(500, "预测失败")

    row = result.iloc[0]
    return {
        "device_type": req.device_type,
        "y_physics": float(row["y_phy"]),
        "y_residual": float(row["y_residual"]),
        "y_predict": float(row["y_predict"]),
        "in_domain": bool(row["in_domain"]),
    }


@app.post("/api/simulate")
async def simulate(req: SimulateRequest):
    """模拟计算 - 给定输入参数计算预测值"""
    if req.device_type not in ["chp", "cwp", "ct", "chiller"]:
        raise HTTPException(400, f"无效设备类别: {req.device_type}")

    df = pd.DataFrame([req.features])
    result = predictor.predict(df, req.device_type)

    if result.empty:
        raise HTTPException(500, "模拟计算失败")

    row = result.iloc[0]
    response = {
        "device_type": req.device_type,
        "y_physics": float(row["y_phy"]),
        "y_residual": float(row["y_residual"]),
        "y_predict": float(row["y_predict"]),
        "in_domain": bool(row["in_domain"]),
        "confidence": "high" if row["in_domain"] else "low",
    }

    if req.y_actual is not None:
        rel_error = abs(req.y_actual - row["y_predict"]) / max(abs(req.y_actual), 1e-6)
        response["y_actual"] = req.y_actual
        response["abs_error"] = float(abs(req.y_actual - row["y_predict"]))
        response["rel_error"] = float(rel_error)

    return response


@app.post("/api/predict/batch")
async def predict_batch(req: BatchPredictRequest):
    """批量预测"""
    if req.device_type not in ["chp", "cwp", "ct", "chiller"]:
        raise HTTPException(400, f"无效设备类别: {req.device_type}")

    df = pd.DataFrame(req.records)
    result = predictor.predict(df, req.device_type)

    if result.empty:
        raise HTTPException(500, "批量预测失败")

    return {
        "device_type": req.device_type,
        "predictions": result.to_dict(orient="records"),
    }


@app.get("/api/training-domain/{device_type}")
async def get_training_domain(device_type: str):
    """获取训练域配置"""
    pred = predictor.predictors.get(device_type)
    if not pred:
        raise HTTPException(404, f"模型未加载: {device_type}")
    return {"device_type": device_type, "domain": pred["domain"]}


@app.get("/api/scatter/{device_type}")
async def get_scatter_data(
    device_type: str,
    x_feature: str = Query(None, description="x轴特征"),
    target: str = Query(None, description="目标变量: power/cop"),
    n: int = Query(500, description="采样点数", ge=50, le=2000),
):
    """散点图数据 - 采样实际值与预测值"""
    if device_type not in DEVICE_CONFIG:
        raise HTTPException(400, f"无效设备类别: {device_type}")

    pred = predictor.predictors.get(device_type)
    if not pred or not pred["model"]:
        raise HTTPException(404, f"模型未加载: {device_type}")

    cfg = DEVICE_CONFIG[device_type]
    is_cop = (target == "cop" and device_type == "chiller")

    # 确定 x 轴特征
    x_feat = x_feature or cfg["x_features"][0]["key"]
    y_feat = "cop_group" if is_cop else cfg["y_feature"]

    # 构建查询列
    extra_cols = []
    if is_cop:
        extra_cols = ["q_chw", "power_chiller_total"]
    all_cols = list(dict.fromkeys(
        pred["feature_cols"] + [x_feat, y_feat] + extra_cols
    ))
    cols_str = ", ".join([f"`{c}`" for c in all_cols])

    try:
        data_dir = Path(__file__).parent.parent.parent / "data"
        parquet_path = data_dir / f"{cfg['table']}.parquet"
        if parquet_path.exists():
            df_full = pd.read_parquet(parquet_path, columns=all_cols)
            # 随机采样
            sample_n = min(n, len(df_full))
            df = df_full.sample(n=sample_n, random_state=None).reset_index(drop=True)
        else:
            # 回退到数据库查询
            from common.database import read_sql
            query = f"SELECT {cols_str} FROM {cfg['table']} WHERE RAND() < 0.002 LIMIT {n}"
            df = read_sql(query)
    except Exception as e:
        logger.error("散点数据查询失败: %s", e)
        raise HTTPException(500, f"数据加载失败: {e}")

    if df.empty:
        return {
            "scatter_data": [], "x_feature": x_feat, "y_feature": y_feat,
            "x_label": x_feat, "y_label": "能效比COP" if is_cop else cfg["y_label"],
            "chart_title": cfg.get("chart_title", ""),
            "available_x_features": cfg["x_features"],
        }

    # 运行预测
    result = predictor.predict(df, device_type)
    if result.empty:
        raise HTTPException(500, "预测失败")

    # 构建散点数据
    scatter = []
    for i in range(len(df)):
        x_val = df.iloc[i].get(x_feat)
        y_actual = df.iloc[i].get(y_feat)
        if pd.isna(x_val) or pd.isna(y_actual):
            continue
        x_val, y_actual = float(x_val), float(y_actual)

        if is_cop:
            # 功率单位实际为 kW，重新计算 COP
            actual_power = float(df.iloc[i].get("power_chiller_total", 0))
            q_chw = df.iloc[i].get("q_chw", 0)
            q_chw = float(q_chw) if pd.notna(q_chw) else 0
            pred_power = float(result.iloc[i]["y_predict"])
            y_actual = q_chw / actual_power if actual_power > 1.0 else None
            y_predict = q_chw / pred_power if pred_power > 1.0 else None
        else:
            y_predict = float(result.iloc[i]["y_predict"])

        scatter.append({
            "x": round(x_val, 4),
            "y_actual": round(y_actual, 4),
            "y_predict": round(y_predict, 4) if y_predict is not None else None,
        })

    x_label = next(
        (f["label"] for f in cfg["x_features"] if f["key"] == x_feat), x_feat
    )

    return {
        "scatter_data": scatter,
        "x_feature": x_feat,
        "y_feature": y_feat,
        "x_label": x_label,
        "y_label": "能效比COP" if is_cop else cfg["y_label"],
        "chart_title": cfg.get("chart_title", ""),
        "available_x_features": cfg["x_features"],
        "sim_inputs": cfg["sim_inputs"],
        "output_label": "预测COP" if is_cop else cfg["output_label"],
        "output_unit": cfg["output_unit"],
    }


@app.get("/api/defaults/{device_type}")
async def get_defaults(device_type: str):
    """获取模拟默认参数（训练域中值）"""
    if device_type not in DEVICE_CONFIG:
        raise HTTPException(400, f"无效设备类别: {device_type}")

    pred = predictor.predictors.get(device_type)
    if not pred:
        raise HTTPException(404, f"模型未加载: {device_type}")

    domain = pred["domain"]
    defaults = {}
    for col, bounds in domain.items():
        defaults[col] = round((bounds["min"] + bounds["max"]) / 2, 2)

    return {
        "device_type": device_type,
        "defaults": defaults,
        "sim_inputs": DEVICE_CONFIG[device_type]["sim_inputs"],
    }


def _device_name(device_type: str) -> str:
    names = {
        "chp": "冷冻泵类模型",
        "cwp": "冷却泵类模型",
        "ct": "冷却塔类模型",
        "chiller": "冷机类模型",
    }
    return names.get(device_type, device_type)


if __name__ == "__main__":
    import uvicorn
    cfg = get_config()["api"]
    uvicorn.run("apps.api.main:app", host=cfg["host"], port=int(cfg["port"]), reload=False)
