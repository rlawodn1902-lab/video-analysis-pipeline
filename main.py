"""
영상 자동 분석 파이프라인 — FastAPI 서버

엔드포인트:
  GET  /                → index.html
  POST /upload          → 영상 업로드 후 job_id 반환
  WS   /ws/{job_id}     → 분석 진행률 실시간 스트리밍
  GET  /download/{job_id}/{filename} → 결과 파일 다운로드
  GET  /status/{job_id} → 현재 작업 상태 조회
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

import openai
from dotenv import load_dotenv
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

load_dotenv()

# ─── 설정 ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
STATIC_DIR = BASE_DIR / "static"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "2000"))

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".wmv", ".flv", ".webm", ".m4v"}

# ─── FastAPI 앱 ───────────────────────────────────────────────────────────────
app = FastAPI(title="영상 자동 분석 파이프라인", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# 작업 상태 저장소 (메모리)
# {job_id: {"status": str, "files": {...}, "error": str|None}}
jobs: dict[str, dict[str, Any]] = {}

# WebSocket 연결 저장소 {job_id: (WebSocket, event_loop)}
ws_connections: dict[str, tuple[WebSocket, asyncio.AbstractEventLoop]] = {}


# ─── 라우터 ───────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.post("/upload")
async def upload_video(
    file: UploadFile = File(...),
    scene_threshold: float = Form(27.0),
):
    """영상 파일을 업로드하고 job_id를 반환합니다."""
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"지원하지 않는 파일 형식입니다. 허용 형식: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    job_id = str(uuid.uuid4())
    job_dir = UPLOAD_DIR / job_id
    job_dir.mkdir(parents=True)

    video_path = job_dir / (Path(file.filename or "video").stem + ext)
    with open(video_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    jobs[job_id] = {
        "status": "uploaded",
        "video_path": str(video_path),
        "scene_threshold": scene_threshold,
        "files": {},
        "error": None,
        "progress": [],
    }

    return {"job_id": job_id, "filename": file.filename}


@app.websocket("/ws/{job_id}")
async def websocket_analyze(websocket: WebSocket, job_id: str):
    """WebSocket 연결을 통해 분석 진행률을 실시간 전송합니다."""
    await websocket.accept()

    if job_id not in jobs:
        await websocket.send_json({"type": "error", "message": "유효하지 않은 job_id입니다."})
        await websocket.close()
        return

    loop = asyncio.get_event_loop()
    ws_connections[job_id] = (websocket, loop)

    try:
        # 분석 파이프라인을 별도 스레드에서 실행
        await loop.run_in_executor(
            None,
            _run_pipeline_sync,
            job_id,
        )
    except WebSocketDisconnect:
        pass
    finally:
        ws_connections.pop(job_id, None)


def _send_progress(job_id: str, step: int, total_steps: int, message: str, detail: str = ""):
    """동기 컨텍스트에서 WebSocket으로 진행률 메시지를 전송합니다."""
    payload = {
        "type": "progress",
        "step": step,
        "total_steps": total_steps,
        "message": message,
        "detail": detail,
        "percent": int(step / total_steps * 100),
    }
    jobs[job_id]["progress"].append(payload)
    _send_ws_sync(job_id, payload)


def _run_pipeline_sync(job_id: str):
    """동기 파이프라인 실행 (스레드풀에서 호출)."""
    from pipeline.audio import extract_audio
    from pipeline.correction import correct_subtitles
    from pipeline.metadata import build_metadata
    from pipeline.notify import notify_done, notify_error
    from pipeline.scene import analyze_scenes
    from pipeline.technical import run_technical_analysis
    from pipeline.whisper_stt import transcribe

    job = jobs[job_id]
    video_path = job["video_path"]
    scene_threshold = job.get("scene_threshold", 27.0)

    out_dir = OUTPUT_DIR / job_id
    out_dir.mkdir(parents=True, exist_ok=True)

    TOTAL_STEPS = 7

    def progress(step: int, msg: str, detail: str = ""):
        _send_ws_sync(job_id, {
            "type": "progress",
            "step": step,
            "total_steps": TOTAL_STEPS,
            "percent": int(step / TOTAL_STEPS * 100),
            "message": msg,
            "detail": detail,
        })

    try:
        # STEP 1: 기술 분석
        jobs[job_id]["status"] = "analyzing"
        progress(1, "기술 분석 중...", "블랙 구간, 무음 구간, 프리즈 프레임, 소리 튐 검출")
        technical_result = run_technical_analysis(video_path)

        # STEP 2: 오디오 추출
        progress(2, "오디오 추출 중...", "FFmpeg → 16kHz 모노 WAV")
        audio_path = extract_audio(video_path, output_dir=str(out_dir))

        # STEP 3: Whisper STT
        progress(3, "Whisper 모델 로드 중...", "최초 실행 시 medium 모델(1.42GB) 자동 다운로드 — 완료 후 STT 시작")

        def on_whisper_loaded():
            progress(3, "Whisper 음성인식 중...", "모델 로드 완료 → 음성 전사 시작")

        original_srt_path, segments = transcribe(
            audio_path,
            output_dir=str(out_dir),
            model_name="medium",
            language="ko",
            on_model_loaded=on_whisper_loaded,
        )

        # STEP 4: GPT 자막 교정
        progress(4, "GPT-4o 자막 교정 중...", "오탈자·맞춤법 교정 (사투리 유지, 타임코드 불변)")
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY가 .env에 설정되지 않았습니다.")
        client = openai.OpenAI(api_key=api_key)

        corrected_srt_path, total_lines, corrected_lines = correct_subtitles(
            original_srt_path,
            output_dir=str(out_dir),
            openai_client=client,
        )

        # STEP 5 & 6: 장면 감지 + GPT Vision
        scene_count_holder = [0]

        def scene_progress(current: int, total: int, msg: str):
            detail = f"장면 {current}/{total} Vision 분석"
            _send_ws_sync(job_id, {
                "type": "progress",
                "step": 5,
                "total_steps": TOTAL_STEPS,
                "percent": int((4 + current / max(total, 1)) / TOTAL_STEPS * 100),
                "message": "장면 감지 및 GPT Vision 분석 중...",
                "detail": detail,
            })
            scene_count_holder[0] = current

        progress(5, "장면 감지 중...", f"민감도 threshold={scene_threshold}")
        scenes = analyze_scenes(
            video_path,
            threshold=scene_threshold,
            openai_client=client,
            progress_callback=scene_progress,
        )

        # STEP 7: 메타데이터 통합
        progress(6, "메타데이터 통합 중...", "JSON 파일 생성")
        metadata_path = build_metadata(
            video_path=video_path,
            technical_result=technical_result,
            scenes=scenes,
            total_subtitle_lines=total_lines,
            corrected_subtitle_lines=corrected_lines,
            original_srt_path=original_srt_path,
            corrected_srt_path=corrected_srt_path,
            output_dir=str(out_dir),
        )

        progress(7, "분석 완료!", "모든 출력 파일이 준비되었습니다.")

        jobs[job_id]["status"] = "done"
        jobs[job_id]["files"] = {
            "original_srt": Path(original_srt_path).name,
            "corrected_srt": Path(corrected_srt_path).name,
            "metadata_json": Path(metadata_path).name,
        }

        _send_ws_sync(job_id, {
            "type": "done",
            "files": jobs[job_id]["files"],
            "job_id": job_id,
        })

        # 텔레그램 완료 알림
        notify_done(
            filename=Path(video_path).name,
            scenes=len(scenes),
            total_lines=total_lines,
            corrected_lines=corrected_lines,
        )

    except Exception as exc:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"] = str(exc)
        _send_ws_sync(job_id, {
            "type": "error",
            "message": str(exc),
        })
        # 텔레그램 실패 알림
        notify_error(
            filename=Path(video_path).name,
            error_msg=str(exc),
        )
        raise


def _send_ws_sync(job_id: str, payload: dict[str, Any]):
    """동기(스레드) 컨텍스트에서 비동기 WebSocket으로 메시지를 전송합니다."""
    entry = ws_connections.get(job_id)
    if entry is None:
        return
    ws, loop = entry
    try:
        future = asyncio.run_coroutine_threadsafe(ws.send_json(payload), loop)
        future.result(timeout=5)
    except Exception:
        pass


@app.get("/download/{job_id}/{filename}")
async def download_file(job_id: str, filename: str):
    """분석 결과 파일을 다운로드합니다."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="작업을 찾을 수 없습니다.")

    file_path = OUTPUT_DIR / job_id / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="파일을 찾을 수 없습니다.")

    # 경로 탈출 방지
    try:
        file_path.resolve().relative_to((OUTPUT_DIR / job_id).resolve())
    except ValueError:
        raise HTTPException(status_code=403, detail="접근이 거부되었습니다.")

    return FileResponse(
        path=str(file_path),
        filename=filename,
        media_type="application/octet-stream",
    )


@app.get("/status/{job_id}")
async def get_status(job_id: str):
    """작업 상태를 반환합니다."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="작업을 찾을 수 없습니다.")
    job = jobs[job_id]
    return {
        "job_id": job_id,
        "status": job["status"],
        "files": job.get("files", {}),
        "error": job.get("error"),
    }


# ─── 진입점 ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
