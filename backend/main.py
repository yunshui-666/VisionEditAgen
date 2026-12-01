import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import re
import time
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import UploadFile

from backend.config import ROOT, Settings, load_settings
from backend.demo import DEMO_INSTRUCTION, demo_room
from backend.models import DEFAULT_TASK_RETRIES, MAX_TASK_RETRIES, JobCreate, ManualRegion, RollbackRequest
from backend.service import Service
from backend.storage.database import TERMINAL

SESSION = "visionedit_session"
PRIVATE_HEADERS = {"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"}


def service_for(request: Request) -> Service:
    return request.app.state.service


def owner_for(request: Request, service: Service = Depends(service_for)) -> str:
    owner = service.db.session(request.cookies.get(SESSION))
    if not owner:
        raise HTTPException(401, "请先建立工作台会话")
    return owner


def owned_job(job_id: str, owner: str = Depends(owner_for),
              service: Service = Depends(service_for)) -> str:
    try:
        service.db.job(job_id, owner)
    except KeyError as error:
        raise HTTPException(404, "任务不存在") from error
    return job_id


def png(path: Path) -> FileResponse:
    if not path.is_file():
        raise HTTPException(404, "图片不存在")
    return FileResponse(path, headers=PRIVATE_HEADERS, media_type="image/png")


async def bounded_upload(request: Request, max_bytes: int) -> bytes:
    content_type = request.headers.get("content-type", "").lower()
    if not content_type.startswith("multipart/form-data;"):
        raise HTTPException(415, "请使用 multipart/form-data 上传图片")
    maximum = max_bytes + 65536
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > maximum:
        raise HTTPException(413, "上传文件超过大小限制")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > maximum:
            raise HTTPException(413, "上传文件超过大小限制")
        body.extend(chunk)

    async def receive():
        return {"type": "http.request", "body": bytes(body), "more_body": False}

    bounded = Request(request.scope, receive=receive)
    async with bounded.form(max_files=1, max_fields=1) as form:
        field = form.get("file")
        if not isinstance(field, UploadFile):
            raise HTTPException(422, "表单需要 file 图片字段")
        data = await field.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(413, "上传文件超过大小限制")
        return data


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        service = Service(config)
        app.state.service = service
        service.recover()
        try:
            yield
        finally:
            await asyncio.to_thread(service.close)

    app = FastAPI(title="VisionEdit Agent", description="基于视觉反馈的自主图像编辑智能体",
                  lifespan=lifespan)

    @app.middleware("http")
    async def restrict_writes(request: Request, call_next):
        if request.url.path.startswith("/api/") and request.method in ("POST", "PUT", "PATCH", "DELETE"):
            origin = request.headers.get("origin")
            if origin:
                expected = config.public_origin.rstrip("/")
                parsed = urlsplit(origin)
                allowed = (origin == expected) if expected else (
                    parsed.scheme in ("http", "https") and parsed.netloc == request.headers.get("host"))
                if not allowed:
                    return JSONResponse({"detail": "拒绝跨源写入"}, status_code=403)
            if request.headers.get("sec-fetch-site") == "cross-site":
                return JSONResponse({"detail": "拒绝跨站写入"}, status_code=403)
            length = request.headers.get("content-length", "")
            if request.url.path != "/api/images/upload" and length.isdigit() and int(length) > 65536:
                return JSONResponse({"detail": "请求过大"}, status_code=413)
        return await call_next(request)

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.post("/api/session")
    def session(request: Request, response: Response, service: Service = Depends(service_for)):
        if not service.db.session(request.cookies.get(SESSION)):
            token, _ = service.db.new_session()
            response.set_cookie(SESSION, token, httponly=True, secure=config.secure_cookie,
                                samesite="strict", max_age=60*60*24*30, path="/")
        response.headers.update(PRIVATE_HEADERS)
        enabled = {"mock": True, "wanx": config.cloud_available, "wanx27": config.cloud_available,
                   "seedream": config.seedream_available}
        return {
            "default_provider": config.default_provider if enabled[config.default_provider] else "mock",
            "cloud_available": config.cloud_available,
            "seedream_available": config.seedream_available,
            "retry_limits": {"default_per_task": DEFAULT_TASK_RETRIES, "max_per_task": MAX_TASK_RETRIES},
            "models": {"llm": config.deepseek_model, "vlm": config.qwen_vl_model,
                       "image": service.models["wanx"][1].capabilities.model,
                       "wanx27": service.models["wanx27"][1].capabilities.model,
                       "seedream": service.models["seedream"][1].capabilities.model},
            "max_upload_mb": config.max_upload_mb,
        }

    @app.post("/api/images/upload", status_code=201, openapi_extra={"requestBody": {
        "required": True, "content": {"multipart/form-data": {"schema": {
            "type": "object", "required": ["file"],
            "properties": {"file": {"type": "string", "format": "binary"}},
        }}},
    }})
    async def upload(request: Request, owner: str = Depends(owner_for), service: Service = Depends(service_for)):
        data = await bounded_upload(request, config.max_upload_mb * 1024**2)
        try:
            image = await asyncio.to_thread(service.images.normalize, data)
            result = await asyncio.to_thread(service.save_upload, owner, image)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return {key: value for key, value in result.items() if key != "asset"}

    @app.post("/api/images/demo", status_code=201)
    def demo(owner: str = Depends(owner_for), service: Service = Depends(service_for)):
        result = service.save_upload(owner, demo_room())
        return {**{key: value for key, value in result.items() if key != "asset"}, "instruction": DEMO_INSTRUCTION}

    @app.get("/api/images/{image_id}")
    def original(image_id: str, owner: str = Depends(owner_for), service: Service = Depends(service_for)):
        row = service.db.image(image_id, owner)
        if row is None:
            raise HTTPException(404, "图片不存在")
        return png(service.images.path(row["path"]))

    @app.post("/api/jobs", status_code=202)
    def create(data: JobCreate, owner: str = Depends(owner_for), service: Service = Depends(service_for)):
        try:
            job = service.create_job(owner, data)
        except KeyError as error:
            raise HTTPException(404, "图片不存在") from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        service.schedule(job)
        return {"job_id": job, "status": "queued", "events_url": f"/api/jobs/{job}/events"}

    @app.get("/api/jobs/{job_id}")
    def job_view(job_id: str = Depends(owned_job), owner: str = Depends(owner_for),
                 service: Service = Depends(service_for)):
        return service.job_view(job_id, owner)

    @app.get("/api/jobs/{job_id}/events")
    async def events(request: Request, job_id: str = Depends(owned_job), service: Service = Depends(service_for)):
        last = request.headers.get("last-event-id", "")
        after = int(last) if re.fullmatch(r"\d{1,18}", last) else 0

        async def generate():
            cursor = after
            heartbeat = time.monotonic()
            while not await request.is_disconnected():
                batch = await asyncio.to_thread(service.db.events, job_id, cursor)
                for event in batch:
                    cursor = event["id"]
                    event_json = json.dumps(event, ensure_ascii=False)
                    yield f"id: {cursor}\ndata: {event_json}\n\n"
                if len(batch) >= 250:
                    continue
                row = await asyncio.to_thread(service.db.job, job_id)
                if row["status"] in TERMINAL:
                    # A final transaction may have committed after the preceding batch query.
                    remaining = await asyncio.to_thread(service.db.events, job_id, cursor, 1)
                    if remaining:
                        continue
                    yield 'event: end\ndata: {"status":"' + row["status"] + '"}\n\n'
                    break
                if time.monotonic() - heartbeat > 10:
                    heartbeat = time.monotonic()
                    yield ": heartbeat\n\n"
                await asyncio.sleep(.25)

        return StreamingResponse(generate(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"})

    @app.get("/api/jobs/{job_id}/versions")
    def versions(job_id: str = Depends(owned_job), service: Service = Depends(service_for)):
        return [service.version_view(job_id, item) for item in service.versions.list(job_id)]

    @app.get("/api/jobs/{job_id}/versions/{version_id}/assets/{kind}")
    def version_asset(version_id: str, kind: str, job_id: str = Depends(owned_job),
                      service: Service = Depends(service_for)):
        if kind not in ("image", "mask", "overlay"):
            raise HTTPException(404, "资产不存在")
        try:
            version = service.versions.get(job_id, version_id)
            path = getattr(version, f"{kind}_path")
        except KeyError as error:
            raise HTTPException(404, "版本不存在") from error
        if not path:
            raise HTTPException(404, "资产不存在")
        return png(service.images.path(path))

    @app.get("/api/jobs/{job_id}/live-overlay/{asset_id}")
    def live_mask(asset_id: str, job_id: str = Depends(owned_job), service: Service = Depends(service_for)):
        if not re.fullmatch(r"v-[a-zA-Z0-9_-]{1,70}-overlay\.png", asset_id):
            raise HTTPException(404, "预览不存在")
        return png(service.images.path(f"{job_id}/{asset_id}"))

    @app.get("/api/jobs/{job_id}/report")
    def report(job_id: str = Depends(owned_job), owner: str = Depends(owner_for),
               service: Service = Depends(service_for)):
        events = []
        after = 0
        while batch := service.db.events(job_id, after):
            events.extend(batch)
            after = batch[-1]["id"]
        return {"job": service.job_view(job_id, owner),
                "versions": [service.version_view(job_id, v) for v in service.versions.list(job_id)],
                "reflections": [event for event in events if event["kind"] == "reflection"],
                "events": events}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str = Depends(owned_job), service: Service = Depends(service_for)):
        try:
            service.db.cancel(job_id)
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
        return {"status": "canceled"}

    @app.post("/api/jobs/{job_id}/rollback")
    def rollback(data: RollbackRequest, job_id: str = Depends(owned_job), service: Service = Depends(service_for)):
        try:
            target = service.versions.restore(job_id, data.version_id)
        except KeyError as error:
            raise HTTPException(404, "版本不存在") from error
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
        return service.version_view(job_id, target)

    @app.post("/api/jobs/{job_id}/grounding", status_code=202)
    def confirm(data: ManualRegion, job_id: str = Depends(owned_job), service: Service = Depends(service_for)):
        try:
            service.confirm(job_id, data.task_id, data.bbox)
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
        return {"job_id": job_id, "status": "queued"}

    build = ROOT / "frontend" / "dist"
    if (build / "index.html").is_file():
        app.mount("/", StaticFiles(directory=build, html=True), name="workbench")

    return app


app = create_app()
