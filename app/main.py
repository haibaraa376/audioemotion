"""本地语音情感工作台。"""

from contextlib import asynccontextmanager, contextmanager
import json
import logging
from pathlib import Path
import shutil
from threading import Lock
from typing import Literal, get_args
from uuid import UUID, uuid4

from fastapi import FastAPI, Form, HTTPException, Query, UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np
import soundfile as sf

from src.audio_utils import fit_audio, read_audio
from src.inference import AudioError, InferenceEngine, NAMES, NEGATIVE
from . import database as db

STATIC = Path(__file__).parent / "static"
FIGURES = ("training_curves.png", "noise_robustness_gaussian.png", "noise_robustness_esc50.png",
           "confusion_matrix_tf_msanet.png", "efficiency_tradeoff.png")
MIB = 1024 ** 2
MAX_FILE = 30 * MIB
MAX_BATCH = 100 * MIB
MAX_FILES = 10
MAX_SECONDS = 600
lock = Lock()
Kind = Literal["predict", "noise", "long", "batch"]


def cleanup_media(uid, marker):
    folder = db.MEDIA / uid
    if folder.is_symlink() or folder.resolve() != db.MEDIA.resolve() / uid:
        raise OSError("媒体目录异常")
    if folder.exists():
        shutil.rmtree(folder)
    marker.unlink(missing_ok=True)


def retry_cleanup():
    # 标记位于目录外，部分文件删除失败时仍可重试。
    for marker in db.MEDIA.glob("*.pending-delete-*"):
        try:
            uid = UUID(marker.stem)
        except ValueError:
            continue
        if (uid.version != 4 or str(uid) != marker.stem or marker.is_symlink()
                or marker.suffix.removeprefix(".pending-delete-") not in get_args(Kind)):
            continue
        try:
            if db.exists(str(uid)):
                marker.unlink()
            else:
                cleanup_media(str(uid), marker)
        except OSError:
            logging.getLogger(__name__).warning("媒体清理仍待重试：%s", uid)


@asynccontextmanager
async def lifespan(app):
    db.initialize()
    retry_cleanup()
    app.state.engine = InferenceEngine()
    yield


app = FastAPI(title="语音情感识别与辅助质检", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    field = exc.errors()[0]["loc"][-1]
    return JSONResponse({"detail": f"请求参数缺失或格式错误（{field}）"}, status_code=422)


@app.exception_handler(StarletteHTTPException)
async def http_error(request, exc):
    detail = exc.detail
    if not isinstance(exc, HTTPException):
        detail = {400: "请求格式错误", 404: "资源不存在", 405: "请求方法不支持"}.get(
            exc.status_code, "请求失败")
    return JSONResponse({"detail": detail}, status_code=exc.status_code, headers=exc.headers)


@app.exception_handler(Exception)
async def unexpected(request, exc):
    return JSONResponse({"detail": "服务处理失败，请检查模型和本地存储"}, status_code=500)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/models")
def models():
    return app.state.engine.list_models()


def check_models(ids):
    if not ids or len(ids) != len(set(ids)) or any(name not in NAMES for name in ids):
        raise HTTPException(400, "请选择有效且不重复的模型")
    available = {m["model_id"] for m in models() if m["weight_exists"]}
    if not set(ids) <= available:
        raise HTTPException(503, "所选模型权重缺失")


def ensure_wav(path):
    """保留标准 PCM WAV，其他编码逐块转为浮点 WAV，避免量化或限幅。"""
    info = sf.info(path)
    if info.frames <= 0 or info.samplerate <= 0:
        raise HTTPException(400, "音频无有效采样")
    if info.frames > info.samplerate * MAX_SECONDS:
        raise HTTPException(413, "录音超过 10 分钟")
    if info.format == "WAV" and info.subtype in ("PCM_16", "FLOAT") and info.channels <= 2:
        return
    temporary = path.with_suffix(".tmp")
    try:
        with sf.SoundFile(path) as source, sf.SoundFile(
            temporary, "w", samplerate=info.samplerate, channels=1, format="WAV", subtype="FLOAT"
        ) as target:
            for block in source.blocks(blocksize=65536, dtype="float32", always_2d=True):
                if not np.isfinite(block).all():
                    raise HTTPException(400, "音频包含非有限值")
                target.write(block.mean(axis=1))
            if not target.frames:
                raise HTTPException(400, "音频无有效采样")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def upload(file, path, total):
    size = 0
    with path.open("xb") as out:
        while chunk := file.file.read(1024 * 1024):
            size += len(chunk)
            if total + size > MAX_BATCH:
                raise HTTPException(413, "批量上传总量超过 100 MiB")
            if size > MAX_FILE:
                raise HTTPException(413, "单文件超过 30 MiB")
            out.write(chunk)
    if not size:
        raise HTTPException(400, "音频文件为空")
    try:
        ensure_wav(path)
    except (RuntimeError, ValueError):
        raise HTTPException(400, "无法解码音频")
    return total + size


@contextmanager
def workspace():
    uid = str(uuid4())
    folder = db.MEDIA / uid
    folder.mkdir()
    try:
        yield uid, folder
    except (AudioError, ValueError) as exc:
        shutil.rmtree(folder)
        message = "分析区间为纯静音" if "纯静音" in str(exc) else "音频或分析参数无效"
        raise HTTPException(400, message)
    except FileNotFoundError:
        shutil.rmtree(folder)
        raise HTTPException(503, "模型权重或噪声资源缺失")
    except Exception:
        shutil.rmtree(folder)
        raise


def add_media(item, uid, key):
    item.update(audio_key=key, audio_url=f"/api/media/{uid}/{key}")


@app.post("/api/predict")
def predict(file: UploadFile, model_id: str = Form()):
    check_models([model_id])
    with lock, workspace() as (uid, folder):
        path = folder / "original.wav"
        upload(file, path, 0)
        engine = app.state.engine
        result = engine.predict(path, model_id)
        result.update(record_id=uid, filename=file.filename, audio_preview=engine.audio_preview(path))
        add_media(result, uid, path.name)
        db.save("predict", uid, result)
        return result


@app.post("/api/noise/simulate")
def simulate(file: UploadFile, model_ids: list[str] = Form(), noise_type: Literal["gaussian", "esc50"] = Form(),
             snr_db: float = Form(ge=-5, le=20), seed: int = Form(42, ge=0, le=2**53 - 1)):
    check_models(model_ids)
    with lock, workspace() as (uid, folder):
        source = folder / "original.wav"
        upload(file, source, 0)
        engine = app.state.engine
        try:
            result = engine.compare_noise(source, model_ids, noise_type, snr_db, seed, folder / "noisy.wav")
        except ValueError as exc:
            if noise_type == "esc50" and "ESC-50" in str(exc):
                raise HTTPException(503, "ESC-50 测试噪声不可用")
            raise
        result.pop("output_path")
        clean = fit_audio(read_audio(source, engine.rate), engine.samples)
        sf.write(folder / "clean.wav", clean.numpy(), engine.rate, subtype="FLOAT")
        source.unlink()
        result.update(record_id=uid, filename=file.filename, noisy_audio_key="noisy.wav",
                      noisy_audio_url=f"/api/media/{uid}/noisy.wav")
        add_media(result, uid, "clean.wav")
        db.save("noise", uid, result)
        return result


def qc(files, model_id, threshold, labels, batch):
    check_models([model_id])
    engine = app.state.engine
    if not labels or not set(labels) <= set(engine.labels) or len(labels) != len(set(labels)):
        raise HTTPException(400, "请选择有效且不重复的筛查类别")
    if not files or len(files) > MAX_FILES:
        raise HTTPException(413, "每批限 1 至 10 个文件")
    if sum(file.size or 0 for file in files) > MAX_BATCH:
        raise HTTPException(413, "批量上传总量超过 100 MiB")
    with lock, workspace() as (uid, folder):
        paths, items = [], []
        total = 0
        for index, file in enumerate(files):
            path = folder / f"{index}.wav"
            item = dict(index=index, filename=file.filename or "未命名音频")
            items.append(item)
            try:
                total = upload(file, path, total)
            except HTTPException as exc:
                if not batch:
                    raise
                path.unlink(missing_ok=True)
                item.update(status="error", error=exc.detail)
            else:
                paths.append(path)
        if batch:
            result = engine.analyze_batch(paths, model_id, threshold, labels) if paths else {"items": []}
            for path, analyzed in zip(paths, result["items"]):
                item = items[int(path.stem)]
                if analyzed["status"] == "error":
                    path.unlink()
                    item.update(status="error", error="音频解码失败或包含非有限值")
                else:
                    analyzed.pop("filename")
                    analyzed.pop("index")
                    item.update(analyzed)
                    add_media(item, uid, path.name)
            success = sum(item["status"] == "ok" for item in items)
            result.update(items=items, total=len(items), success_count=success, failed_count=len(items)-success)
        else:
            result = engine.analyze_long(paths[0], model_id, threshold, labels)
            result.update(filename=items[0]["filename"], status="ok")
            add_media(result, uid, paths[0].name)
        result.update(task_id=uid, model_id=model_id, threshold=threshold, negative_labels=labels)
        db.save("batch" if batch else "long", uid, result)
        return result


@app.post("/api/qc/long")
def long(file: UploadFile, model_id: str = Form(), threshold: float = Form(0.6, ge=0, le=1),
         negative_labels: list[str] = Form(list(NEGATIVE))):
    return qc([file], model_id, threshold, negative_labels, False)


@app.post("/api/qc/batch")
def batch(files: list[UploadFile], model_id: str = Form(), threshold: float = Form(0.6, ge=0, le=1),
          negative_labels: list[str] = Form(list(NEGATIVE))):
    return qc(files, model_id, threshold, negative_labels, True)


@app.get("/api/history")
def history(kind: Kind | None = None, model_id: str | None = None, q: str = "",
            limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0), id: UUID | None = None):
    if id:
        result = db.detail(str(id), kind)
        if result is None:
            raise HTTPException(404, "记录不存在")
        return result
    return db.history(kind, model_id, q, limit=limit, offset=offset)


@app.get("/api/history/export")
def export(kind: Kind | None = None, model_id: str | None = None, q: str = "", id: UUID | None = None):
    items = db.history(kind, model_id, q, str(id) if id else None)["items"]
    if id and not items:
        raise HTTPException(404, "记录不存在")
    return Response(db.export(items), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="history.csv"'})


@app.delete("/api/history")
def delete(id: UUID, kind: Kind):
    uid = str(id)
    with lock:
        marker = db.MEDIA / f"{uid}.pending-delete-{kind}"
        if db.exists(uid):
            # 先落盘标记，确保数据库提交后即使进程退出也能恢复清理。
            marker.touch()
            if not db.delete(uid, kind):
                marker.unlink()
                raise HTTPException(404, "记录不存在")
        elif not marker.is_file():
            raise HTTPException(404, "记录不存在")
        try:
            cleanup_media(uid, marker)
        except OSError:
            raise HTTPException(500, "记录已删除，媒体清理失败，请重试删除")
    return {"deleted": True, "id": uid}


@app.get("/api/media/{id}/{key}")
def media(id: UUID, key: str):
    uid = str(id)
    path = db.MEDIA / uid / key
    if (key not in db.media_keys(uid) or path.resolve() != db.MEDIA.resolve() / uid / key
            or not path.is_file()):
        raise HTTPException(404, "音频不存在")
    # 旧记录可能只有 WAV 后缀，首次试听时按实际编码修复。
    if sf.info(path).format != "WAV":
        with lock:
            ensure_wav(path)
    return FileResponse(path, media_type="audio/wav")


@app.get("/api/figures/{name}")
def figure(name: str):
    path = db.ROOT / "figures" / name
    if name not in FIGURES or not path.is_file():
        raise HTTPException(404, "实验图表不存在")
    return FileResponse(path, media_type="image/png")


@app.get("/api/experiments")
def experiments():
    missing = []

    def read(path):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            missing.append(path.name)
            return None

    figures = {}
    for name in FIGURES:
        if (db.ROOT / "figures" / name).is_file():
            figures[name] = f"/api/figures/{name}"
        else:
            missing.append(name)
    return dict(summary=read(db.ROOT / "metrics/summary.json"),
                model_profile=read(db.ROOT / "metrics/model_profile.json"), figures=figures,
                energy={name: read(db.ROOT / "logs" / name / "energy.json") for name in NAMES},
                missing=missing)
