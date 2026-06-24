"""
장면 감지 및 GPT-4o Vision 분석 모듈

PySceneDetect의 ContentDetector로 장면 경계를 감지하고,
각 장면의 중앙 프레임을 GPT-4o Vision에 전달해 한국어 설명을 생성합니다.
"""
from __future__ import annotations

import base64
import subprocess
import tempfile
from pathlib import Path
from typing import Any


# ─── 장면 감지 ────────────────────────────────────────────────────────────────

def detect_scenes(video_path: str, threshold: float = 27.0) -> list[dict[str, Any]]:
    """
    PySceneDetect ContentDetector로 장면 목록을 반환합니다.

    Parameters
    ----------
    video_path : str
        원본 영상 파일 경로
    threshold : float
        장면 전환 민감도 (낮을수록 민감, 기본 27.0)

    Returns
    -------
    list[dict]
        각 장면의 {scene_id, start_sec, end_sec, start_timecode, end_timecode}
    """
    from scenedetect import open_video, SceneManager
    from scenedetect.detectors import ContentDetector

    video = open_video(video_path)
    manager = SceneManager()
    manager.add_detector(ContentDetector(threshold=threshold))
    manager.detect_scenes(video, show_progress=False)

    scene_list = manager.get_scene_list()
    scenes: list[dict[str, Any]] = []

    for i, (start, end) in enumerate(scene_list, start=1):
        scenes.append({
            "scene_id": i,
            "start_sec": start.get_seconds(),
            "end_sec": end.get_seconds(),
            "start_timecode": start.get_timecode(),
            "end_timecode": end.get_timecode(),
        })
    return scenes


# ─── 키프레임 추출 ────────────────────────────────────────────────────────────

def _extract_frame(video_path: str, timestamp_sec: float, output_path: str) -> bool:
    """FFmpeg로 특정 시각의 프레임 한 장을 JPEG로 저장합니다."""
    cmd = [
        "ffmpeg",
        "-y",
        "-ss", str(timestamp_sec),
        "-i", video_path,
        "-frames:v", "1",
        "-q:v", "5",
        output_path,
    ]
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return result.returncode == 0


def _frame_to_base64(image_path: str) -> str:
    """이미지 파일을 base64 문자열로 인코딩합니다."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


# ─── GPT-4o Vision 장면 분석 ─────────────────────────────────────────────────

_SCENE_SYSTEM_PROMPT = """\
당신은 영상 콘텐츠 분석 전문가입니다.
제공된 영상 프레임을 보고 장면의 내용을 한국어로 간결하게 설명해 주세요.
설명은 2~3문장 이내로, 화면에 보이는 사람·장소·행동·분위기를 중심으로 작성합니다.
"""


def _describe_frame(client: Any, b64_image: str) -> str:
    """GPT-4o Vision으로 프레임 이미지를 설명합니다."""
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": _SCENE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64_image}",
                            "detail": "low",
                        },
                    },
                    {"type": "text", "text": "이 영상 프레임의 내용을 설명해 주세요."},
                ],
            },
        ],
        max_tokens=300,
        temperature=0.3,
    )
    return response.choices[0].message.content.strip()


# ─── 메인 함수 ────────────────────────────────────────────────────────────────

def analyze_scenes(
    video_path: str,
    threshold: float = 27.0,
    openai_client: Any = None,
    progress_callback: Any = None,
) -> list[dict[str, Any]]:
    """
    장면 감지 후 각 장면을 GPT-4o Vision으로 분석합니다.

    Parameters
    ----------
    video_path : str
        원본 영상 파일 경로
    threshold : float
        PySceneDetect 감도 (낮을수록 민감, 기본 27.0)
    openai_client : openai.OpenAI
        초기화된 OpenAI 클라이언트
    progress_callback : callable | None
        진행률 콜백 fn(current: int, total: int, message: str)

    Returns
    -------
    list[dict]
        장면 정보 + GPT 설명이 포함된 리스트
    """
    if openai_client is None:
        import openai as _openai
        openai_client = _openai.OpenAI()

    scenes = detect_scenes(video_path, threshold=threshold)
    total = len(scenes)

    with tempfile.TemporaryDirectory() as tmp_dir:
        for i, scene in enumerate(scenes):
            # 장면 중앙 시각의 프레임 추출
            mid_sec = (scene["start_sec"] + scene["end_sec"]) / 2.0
            frame_path = str(Path(tmp_dir) / f"frame_{scene['scene_id']:04d}.jpg")

            description = ""
            if _extract_frame(video_path, mid_sec, frame_path):
                try:
                    b64 = _frame_to_base64(frame_path)
                    description = _describe_frame(openai_client, b64)
                except Exception as e:
                    description = f"[분석 오류: {e}]"
            else:
                description = "[프레임 추출 실패]"

            scene["gpt_description"] = description

            if progress_callback:
                progress_callback(i + 1, total, f"장면 {i + 1}/{total} 분석 완료")

    return scenes
