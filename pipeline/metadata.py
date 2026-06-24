"""
메타데이터 통합 모듈
파이프라인 전체 결과를 단일 JSON 파일로 통합합니다.
"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any


def _get_video_duration(video_path: str) -> float:
    """ffprobe로 영상 길이(초)를 반환합니다."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            video_path,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        info = json.loads(result.stdout)
        return float(info["format"].get("duration", 0.0))
    except (json.JSONDecodeError, KeyError, ValueError):
        return 0.0


def _get_video_info(video_path: str) -> dict[str, Any]:
    """ffprobe로 영상 기본 정보를 반환합니다."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v", "quiet",
            "-print_format", "json",
            "-show_streams",
            "-show_format",
            video_path,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    info: dict[str, Any] = {
        "duration_sec": 0.0,
        "width": None,
        "height": None,
        "fps": None,
        "video_codec": None,
        "audio_codec": None,
        "file_size_mb": None,
    }
    try:
        data = json.loads(result.stdout)
        fmt = data.get("format", {})
        info["duration_sec"] = round(float(fmt.get("duration", 0.0)), 3)
        size_bytes = int(fmt.get("size", 0))
        info["file_size_mb"] = round(size_bytes / (1024 * 1024), 2)

        for stream in data.get("streams", []):
            if stream.get("codec_type") == "video" and info["video_codec"] is None:
                info["video_codec"] = stream.get("codec_name")
                info["width"] = stream.get("width")
                info["height"] = stream.get("height")
                r_fps = stream.get("avg_frame_rate", "0/1")
                try:
                    num, den = r_fps.split("/")
                    info["fps"] = round(int(num) / int(den), 3) if int(den) else None
                except (ValueError, ZeroDivisionError):
                    pass
            elif stream.get("codec_type") == "audio" and info["audio_codec"] is None:
                info["audio_codec"] = stream.get("codec_name")
    except (json.JSONDecodeError, KeyError, ValueError):
        pass
    return info


def build_metadata(
    video_path: str,
    technical_result: dict[str, Any],
    scenes: list[dict[str, Any]],
    total_subtitle_lines: int,
    corrected_subtitle_lines: int,
    original_srt_path: str,
    corrected_srt_path: str,
    output_dir: str | None = None,
) -> str:
    """
    모든 분석 결과를 통합해 메타데이터 JSON 파일을 저장합니다.

    Returns
    -------
    str
        저장된 JSON 파일 경로
    """
    src = Path(video_path)
    dest_dir = Path(output_dir) if output_dir else src.parent
    dest_dir.mkdir(parents=True, exist_ok=True)

    video_info = _get_video_info(video_path)

    # scenes에서 저장이 필요 없는 내부 키 제거 (base64 등은 이미 없음)
    clean_scenes = []
    for scene in scenes:
        clean_scenes.append({
            "scene_id": scene.get("scene_id"),
            "start_timecode": scene.get("start_timecode"),
            "end_timecode": scene.get("end_timecode"),
            "start_sec": round(scene.get("start_sec", 0.0), 3),
            "end_sec": round(scene.get("end_sec", 0.0), 3),
            "gpt_description": scene.get("gpt_description", ""),
        })

    metadata: dict[str, Any] = {
        "analyzed_at": datetime.now().isoformat(timespec="seconds"),
        "filename": src.name,
        "video_info": video_info,
        "technical_issues": {
            "black_segments": technical_result.get("black_segments", []),
            "silence_segments": technical_result.get("silence_segments", []),
            "freeze_segments": technical_result.get("freeze_segments", []),
            "audio_spikes": technical_result.get("audio_spikes", []),
            "summary": {
                "black_count": len(technical_result.get("black_segments", [])),
                "silence_count": len(technical_result.get("silence_segments", [])),
                "freeze_count": len(technical_result.get("freeze_segments", [])),
                "spike_count": len(technical_result.get("audio_spikes", [])),
            },
        },
        "scenes": clean_scenes,
        "scene_count": len(clean_scenes),
        "subtitle_summary": {
            "total_lines": total_subtitle_lines,
            "corrected_lines": corrected_subtitle_lines,
            "correction_rate_pct": (
                round(corrected_subtitle_lines / total_subtitle_lines * 100, 1)
                if total_subtitle_lines > 0 else 0.0
            ),
        },
        "output_files": {
            "original_srt": Path(original_srt_path).name,
            "corrected_srt": Path(corrected_srt_path).name,
        },
    }

    json_path = dest_dir / (src.stem + "_metadata.json")
    json_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return str(json_path)
