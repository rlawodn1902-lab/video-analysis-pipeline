"""
기술 분석 모듈
FFmpeg 필터를 이용해 블랙 구간, 무음 구간, 소리 튐(spike), 프리즈 프레임을 검출합니다.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any


def _run_ffmpeg(args: list[str]) -> str:
    """FFmpeg/ffprobe 명령을 실행하고 stderr(로그) 출력을 반환합니다."""
    result = subprocess.run(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return result.stderr + result.stdout


def detect_black_segments(video_path: str, threshold: float = 0.1, min_duration: float = 0.5) -> list[dict[str, float]]:
    """
    blackdetect 필터로 블랙 구간을 검출합니다.
    threshold: 블랙으로 판단할 픽셀 밝기 임계값 (0~1, 기본 0.1)
    min_duration: 최소 블랙 구간 길이(초, 기본 0.5)
    """
    output = _run_ffmpeg([
        "ffmpeg", "-i", video_path,
        "-vf", f"blackdetect=d={min_duration}:pic_th={threshold}",
        "-an", "-f", "null", "-",
    ])

    segments: list[dict[str, float]] = []
    pattern = re.compile(
        r"black_start:([\d.]+)\s+black_end:([\d.]+)\s+black_duration:([\d.]+)"
    )
    for match in pattern.finditer(output):
        segments.append({
            "start": float(match.group(1)),
            "end": float(match.group(2)),
            "duration": float(match.group(3)),
        })
    return segments


def detect_silence_segments(video_path: str, noise_db: float = -40.0, min_duration: float = 1.0) -> list[dict[str, float]]:
    """
    silencedetect 필터로 무음 구간을 검출합니다.
    noise_db: 무음으로 판단할 소리 크기(dB, 기본 -40dB)
    min_duration: 최소 무음 구간 길이(초, 기본 1.0)
    """
    output = _run_ffmpeg([
        "ffmpeg", "-i", video_path,
        "-af", f"silencedetect=n={noise_db}dB:d={min_duration}",
        "-f", "null", "-",
    ])

    segments: list[dict[str, float]] = []
    starts: list[float] = []

    for line in output.splitlines():
        start_m = re.search(r"silence_start:\s*([\d.]+)", line)
        end_m = re.search(r"silence_end:\s*([\d.]+).*silence_duration:\s*([\d.]+)", line)
        if start_m:
            starts.append(float(start_m.group(1)))
        if end_m and starts:
            start = starts.pop(0)
            segments.append({
                "start": start,
                "end": float(end_m.group(1)),
                "duration": float(end_m.group(2)),
            })
    return segments


def detect_freeze_frames(video_path: str, freeze_duration: float = 2.0, noise_db: float = 0.001) -> list[dict[str, float]]:
    """
    freezedetect 필터로 프리즈 프레임 구간을 검출합니다.
    freeze_duration: 최소 프리즈 길이(초, 기본 2.0)
    noise_db: 변화량 임계값 (기본 0.001)
    """
    output = _run_ffmpeg([
        "ffmpeg", "-i", video_path,
        "-vf", f"freezedetect=n={noise_db}:d={freeze_duration}",
        "-an", "-f", "null", "-",
    ])

    segments: list[dict[str, float]] = []
    starts: list[float] = []

    for line in output.splitlines():
        start_m = re.search(r"freeze_start:\s*([\d.]+)", line)
        end_m = re.search(r"freeze_end:\s*([\d.]+)", line)
        dur_m = re.search(r"freeze_duration:\s*([\d.]+)", line)
        if start_m:
            starts.append(float(start_m.group(1)))
        if end_m and starts:
            start = starts.pop(0)
            duration = float(dur_m.group(1)) if dur_m else float(end_m.group(1)) - start
            segments.append({
                "start": start,
                "end": float(end_m.group(1)),
                "duration": duration,
            })
    return segments


def detect_audio_spikes(video_path: str, sigma_multiplier: float = 2.5) -> list[dict[str, Any]]:
    """
    astats 필터로 프레임별 RMS 레벨을 분석해 평균+sigma*σ 초과 구간을 소리 튐으로 감지합니다.
    volumedetect로 피크를 얻고 astats로 짧은 구간 스캔을 병행합니다.
    """
    # volumedetect로 전체 피크 확인
    output = _run_ffmpeg([
        "ffmpeg", "-i", video_path,
        "-af", "volumedetect",
        "-f", "null", "-",
    ])

    mean_volume = None
    max_volume = None
    for line in output.splitlines():
        mean_m = re.search(r"mean_volume:\s*([-\d.]+)\s*dB", line)
        max_m = re.search(r"max_volume:\s*([-\d.]+)\s*dB", line)
        if mean_m:
            mean_volume = float(mean_m.group(1))
        if max_m:
            max_volume = float(max_m.group(1))

    if mean_volume is None or max_volume is None:
        return []

    # astats 로 1초 단위 블록 RMS 분석
    output2 = _run_ffmpeg([
        "ffmpeg", "-i", video_path,
        "-af", "astats=metadata=1:reset=1,ametadata=print:key=lavfi.astats.Overall.RMS_level:file=-",
        "-f", "null", "-",
    ])

    timestamps: list[float] = []
    rms_values: list[float] = []

    for line in output2.splitlines():
        ts_m = re.search(r"pts_time:([\d.]+)", line)
        rms_m = re.search(r"lavfi\.astats\.Overall\.RMS_level=([-\d.inf]+)", line)
        if ts_m:
            try:
                timestamps.append(float(ts_m.group(1)))
            except ValueError:
                pass
        if rms_m:
            val = rms_m.group(1)
            if val.lower() != "-inf":
                try:
                    rms_values.append(float(val))
                except ValueError:
                    pass

    if not rms_values:
        # volumedetect 결과만 있는 경우 단순 피크 정보 반환
        threshold_db = mean_volume + 15.0
        if max_volume > threshold_db:
            return [{"time": None, "peak_db": max_volume, "mean_db": mean_volume}]
        return []

    import statistics
    mean_rms = statistics.mean(rms_values)
    stdev_rms = statistics.stdev(rms_values) if len(rms_values) > 1 else 0.0
    spike_threshold = mean_rms + sigma_multiplier * stdev_rms

    spikes: list[dict[str, Any]] = []
    for ts, rms in zip(timestamps, rms_values):
        if rms > spike_threshold:
            spikes.append({
                "time": round(ts, 3),
                "rms_db": round(rms, 2),
                "threshold_db": round(spike_threshold, 2),
            })
    return spikes


def run_technical_analysis(video_path: str) -> dict[str, Any]:
    """
    모든 기술 분석을 실행하고 결과 딕셔너리를 반환합니다.
    """
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"영상 파일을 찾을 수 없습니다: {video_path}")

    return {
        "black_segments": detect_black_segments(video_path),
        "silence_segments": detect_silence_segments(video_path),
        "freeze_segments": detect_freeze_frames(video_path),
        "audio_spikes": detect_audio_spikes(video_path),
    }
