import os
import math
import asyncio
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from engine import JetsonTrackingEngine


BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "weights"
STATIC_DIR = BASE_DIR / "static"
WEIGHTS_DIR.mkdir(exist_ok=True)

DEFAULT_CAM = os.getenv("CAMERA_URI", "0").strip()
GIMBAL_IP = os.getenv("GIMBAL_IP", "192.168.144.25").strip()
GIMBAL_PORT = int(os.getenv("GIMBAL_PORT", "37260"))
SENSOR_UDP_PORT = int(os.getenv("SENSOR_UDP_PORT", "5602"))

engine = JetsonTrackingEngine(
    camera_uri=DEFAULT_CAM,
    weights_path=str(WEIGHTS_DIR / "best.pt"),
    udp_port=SENSOR_UDP_PORT,
    gimbal_ip=GIMBAL_IP,
    gimbal_port=GIMBAL_PORT,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    camera_started = engine.start_camera()
    if not camera_started:
        print(
            "[Application] WARNING: Camera did not start. "
            "The API will remain available, but video/detection will be inactive."
        )
    try:
        yield
    finally:
        engine.stop_camera()


app = FastAPI(
    title="AFTC Edge Operational Console",
    lifespan=lifespan,
)

if not STATIC_DIR.is_dir():
    raise RuntimeError(f"Static web directory not found: {STATIC_DIR}")

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ConfigUpdate(BaseModel):
    model_name: Optional[str] = None
    target_class: Optional[str] = None
    conf_thresh: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    iou_thresh: Optional[float] = Field(default=None, ge=0.0, le=1.0)


@app.get("/")
def get_dashboard():
    return FileResponse(
        str(STATIC_DIR / "index.html"),
        headers={"Cache-Control": "no-store"},
    )


@app.get("/health")
def get_health():
    return {
        "status": "running" if engine.running else "idle",
        "camera_open": bool(engine.stream and engine.stream.isOpened()),
        "model_loaded": engine.model is not None,
        "device": engine.device,
        "active_tracks": len(engine.active_tracks),
        "target_class": engine.target_class,
        "version": "2.2.0-aftc-edge",
    }


@app.get("/meta")
def get_meta():
    return {
        "width": engine.FRAME_W,
        "height": engine.FRAME_H,
        "image_width": engine.FRAME_W,
        "image_height": engine.FRAME_H,
        "hfov_deg": 60,
        "vfov_deg": 40,
    }


@app.get("/tracks")
def get_tracks():
    return engine.active_tracks


@app.get("/alerts")
def get_alerts():
    return [
        {
            "track_id": track["track_id"],
            "class": track["object_class"],
            "threat": track["threat_score"],
            "spoof_risk": track["provenance"]["spoof_risk"],
        }
        for track in engine.active_tracks
        if track["threat_score"] >= 0.5
    ]


@app.get("/api/models")
def get_available_models():
    models = sorted(
        file.name
        for file in WEIGHTS_DIR.iterdir()
        if file.is_file() and file.suffix.lower() in {".pt", ".onnx", ".engine"}
    )
    return {
        "models": models,
        "active": Path(engine.weights_path).name if engine.weights_path else None,
        "loaded": engine.model is not None,
        "classes": engine.get_available_classes(),
        "active_class": engine.target_class,
    }


@app.post("/api/config")
def update_config(cfg: ConfigUpdate):
    if cfg.model_name:
        if Path(cfg.model_name).name != cfg.model_name:
            return JSONResponse(
                status_code=400,
                content={"error": "model_name must be a filename inside weights/"},
            )

        target_path = WEIGHTS_DIR / cfg.model_name
        if not target_path.is_file():
            return JSONResponse(
                status_code=404,
                content={"error": f"Model not found: {cfg.model_name}"},
            )

        if not engine.load_model(str(target_path)):
            return JSONResponse(
                status_code=400,
                content={"error": "Failed to load model; check server logs."},
            )

    if cfg.target_class is not None:
        engine.set_target_class(cfg.target_class)

    if cfg.conf_thresh is not None:
        engine.conf_thresh = cfg.conf_thresh

    if cfg.iou_thresh is not None:
        engine.iou_thresh = cfg.iou_thresh

    return {
        "status": "ok",
        "active_model": Path(engine.weights_path).name if engine.weights_path else None,
        "model_loaded": engine.model is not None,
        "classes": engine.get_available_classes(),
        "active_class": engine.target_class,
        "conf": engine.conf_thresh,
        "iou": engine.iou_thresh,
    }


@app.get("/api/telemetry")
def get_telemetry():
    raw_fps = float(getattr(engine, "fps", 0.0))
    safe_fps = round(raw_fps, 1) if math.isfinite(raw_fps) else 0.0
    return {
        "fps": safe_fps,
        "active_tracks": len(engine.active_tracks),
        "model": Path(engine.weights_path).name if engine.weights_path else None,
        "model_loaded": engine.model is not None,
        "target_class": engine.target_class,
        "conf": engine.conf_thresh,
        "iou": engine.iou_thresh,
    }


async def mjpeg_frame_generator():
    try:
        while True:
            frame_bytes = engine.process_frame()
            if frame_bytes is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: "
                    + str(len(frame_bytes)).encode()
                    + b"\r\n\r\n"
                    + frame_bytes
                    + b"\r\n"
                )
            await asyncio.sleep(0.01)
    except (asyncio.CancelledError, GeneratorExit):
        return


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(
        mjpeg_frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
