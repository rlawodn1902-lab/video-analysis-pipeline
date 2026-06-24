"""
로컬 Whisper STT 모듈
openai-whisper 라이브러리를 사용해 오디오를 전사하고 SRT 파일을 생성합니다.
타임코드는 Whisper가 생성한 값 그대로 보존합니다.
"""
from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any


def _seconds_to_srt_time(seconds: float) -> str:
    """초 단위 float → SRT 타임코드 문자열 (HH:MM:SS,mmm)"""
    millis = int(round((seconds % 1) * 1000))
    total_sec = int(seconds)
    h = total_sec // 3600
    m = (total_sec % 3600) // 60
    s = total_sec % 60
    return f"{h:02d}:{m:02d}:{s:02d},{millis:03d}"


def _segments_to_srt(segments: list[dict[str, Any]]) -> str:
    """Whisper 세그먼트 리스트 → SRT 형식 문자열"""
    lines: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        start = _seconds_to_srt_time(seg["start"])
        end = _seconds_to_srt_time(seg["end"])
        text = seg["text"].strip()
        lines.append(f"{idx}\n{start} --> {end}\n{text}\n")
    return "\n".join(lines)


def transcribe(
    audio_path: str,
    output_dir: str | None = None,
    model_name: str = "medium",
    language: str = "ko",
    on_model_loaded: Any = None,
) -> tuple[str, list[dict[str, Any]]]:
    """
    로컬 Whisper 모델로 오디오를 전사하고 원본 SRT 파일을 저장합니다.

    Parameters
    ----------
    audio_path : str
        WAV 파일 경로
    output_dir : str | None
        SRT 저장 디렉터리 (None이면 오디오와 같은 디렉터리)
    model_name : str
        사용할 Whisper 모델 크기 (기본 "medium")
    language : str
        전사 언어 코드 (기본 "ko")

    Returns
    -------
    tuple[str, list[dict]]
        (SRT 파일 경로, Whisper 세그먼트 리스트)
    """
    import whisper  # 런타임 임포트 (선택적 의존성)

    src = Path(audio_path)
    if not src.exists():
        raise FileNotFoundError(f"오디오 파일을 찾을 수 없습니다: {audio_path}")

    dest_dir = Path(output_dir) if output_dir else src.parent
    dest_dir.mkdir(parents=True, exist_ok=True)

    # 모델 로드 (최초 실행 시 자동 다운로드 — medium 약 1.42GB)
    model = whisper.load_model(model_name)

    # 모델 로드 완료 콜백
    if on_model_loaded:
        on_model_loaded()

    result = model.transcribe(
        str(src),
        language=language,
        verbose=False,
        word_timestamps=False,
        condition_on_previous_text=True,
    )

    segments: list[dict[str, Any]] = result.get("segments", [])
    srt_content = _segments_to_srt(segments)

    # 원본 SRT 저장 (타임코드 수정 없음)
    srt_path = dest_dir / (src.stem.replace("_audio", "") + "_original.srt")
    srt_path.write_text(srt_content, encoding="utf-8")

    return str(srt_path), segments
