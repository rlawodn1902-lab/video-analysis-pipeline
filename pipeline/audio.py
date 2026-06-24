"""
오디오 추출 모듈
FFmpeg를 이용해 영상에서 16kHz 모노 WAV 파일로 오디오를 추출합니다.
Whisper STT에 최적화된 포맷입니다.
"""
from __future__ import annotations

import subprocess
from pathlib import Path


def extract_audio(video_path: str, output_dir: str | None = None) -> str:
    """
    영상 파일에서 오디오를 추출해 WAV 파일로 저장합니다.

    Parameters
    ----------
    video_path : str
        원본 영상 파일 경로
    output_dir : str | None
        출력 디렉터리 (None이면 영상과 같은 디렉터리)

    Returns
    -------
    str
        생성된 WAV 파일의 절대 경로
    """
    src = Path(video_path)
    if not src.exists():
        raise FileNotFoundError(f"영상 파일을 찾을 수 없습니다: {video_path}")

    dest_dir = Path(output_dir) if output_dir else src.parent
    dest_dir.mkdir(parents=True, exist_ok=True)

    wav_path = dest_dir / (src.stem + "_audio.wav")

    cmd = [
        "ffmpeg",
        "-y",                        # 덮어쓰기 허용
        "-i", str(src),
        "-vn",                       # 비디오 스트림 무시
        "-acodec", "pcm_s16le",      # 16비트 PCM
        "-ar", "16000",              # 16kHz (Whisper 권장)
        "-ac", "1",                  # 모노
        str(wav_path),
    ]

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"오디오 추출 실패 (exit {result.returncode}):\n{result.stderr}"
        )

    return str(wav_path)
