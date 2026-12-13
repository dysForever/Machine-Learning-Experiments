"""FastAPI 应用：加载本地模型、提供预测、对比、样本与指标接口。"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.schemas import (
    CompareRequest,
    CompareResponse,
    ModelsResponse,
    PredictRequest,
    PredictResponse,
    SamplesResponse,
)
from backend.store import MISSING_MODEL, ModelStore
from ml.registry import MODEL_IDS

LOGGER = logging.getLogger("backend")
FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
DEV_ORIGINS = ["http://127.0.0.1:5173", "http://localhost:5173"]


def create_app(store=None):
    """构建应用；测试可注入指向临时目录的 ModelStore。"""

    @asynccontextmanager
    async def lifespan(app):
        app.state.store = store if store is not None else ModelStore()
        missing = [
            model_id
            for model_id in MODEL_IDS
            if not app.state.store.is_available(model_id)
        ]
        LOGGER.info("已加载 %d/8 个模型", len(MODEL_IDS) - len(missing))
        if missing:
            LOGGER.warning("未加载模型: %s", ", ".join(missing))
        yield

    app = FastAPI(title="手写数字识别实验系统", version="1.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=DEV_ORIGINS,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, exc: RequestValidationError):
        # 原始输入可能包含 NaN 或无穷大，校验响应只返回可序列化的错误信息。
        detail = [
            {field: error[field] for field in ("loc", "msg", "type")}
            for error in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.get("/api/v1/models", response_model=ModelsResponse)
    def list_models(request: Request):
        return {"models": request.app.state.store.model_infos}

    @app.get("/api/v1/samples", response_model=SamplesResponse)
    def list_samples(request: Request):
        samples = request.app.state.store.samples
        if samples is None:
            raise HTTPException(
                status_code=503, detail="本地测试样本不可用，请核对数据和固定划分文件"
            )
        return {"samples": samples}

    @app.post("/api/v1/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest, request: Request):
        store = request.app.state.store
        if payload.model_id not in MODEL_IDS:
            raise HTTPException(status_code=404, detail=f"未登记的模型编号: {payload.model_id}")
        if not store.is_available(payload.model_id):
            raise HTTPException(
                status_code=503,
                detail=MISSING_MODEL.format(model_id=payload.model_id),
            )
        try:
            label, elapsed_ms = store.predict(payload.model_id, payload.values)
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"模型 {payload.model_id} 预测失败: {exc}",
            ) from exc
        return {
            "model_id": payload.model_id,
            "predicted_label": label,
            "inference_ms": elapsed_ms,
        }

    @app.post("/api/v1/compare", response_model=CompareResponse)
    def compare(payload: CompareRequest, request: Request):
        results = request.app.state.store.compare(payload.values)
        if all(item["predicted_label"] is None for item in results):
            payload = {"results": results, "agree": None}
            return JSONResponse(status_code=503, content=payload)
        labels = {item["predicted_label"] for item in results}
        agree = None if None in labels else len(labels) == 1
        return {"results": results, "agree": agree}

    @app.get("/api/v1/metrics")
    def read_metrics(request: Request):
        try:
            return JSONResponse(content=request.app.state.store.read_metrics())
        except OSError as exc:
            raise HTTPException(status_code=503, detail="本地指标文件不可用") from exc
        except ValueError as exc:
            raise HTTPException(status_code=503, detail="本地指标文件无法解析") from exc

    # 构建后的前端由同一服务托管，部署时只需启动后端。
    if FRONTEND_DIST.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")

    return app


app = create_app()
