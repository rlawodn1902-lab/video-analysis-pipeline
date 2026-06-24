"""
GPT-4o 자막 교정 모듈

규칙:
1. SRT 타임코드는 절대 수정하지 않습니다.
2. 텍스트만 GPT에 전달하고, 변경된 항목만 받습니다.
3. 사투리·방언 표현은 교정하지 않고 그대로 유지합니다.
4. corrected.srt에는 변경된 항목만 포함합니다 (원본 타임코드 그대로).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


# ─── SRT 파싱 / 재조립 ────────────────────────────────────────────────────────

def parse_srt(srt_text: str) -> list[dict[str, str]]:
    """SRT 텍스트를 블록 리스트로 파싱합니다."""
    blocks: list[dict[str, str]] = []
    raw_blocks = re.split(r"\n{2,}", srt_text.strip())

    for block in raw_blocks:
        lines = block.strip().splitlines()
        if len(lines) < 3:
            continue
        idx_line = lines[0].strip()
        tc_line = lines[1].strip()
        text = "\n".join(lines[2:]).strip()

        if not re.match(r"^\d+$", idx_line):
            continue
        if "-->" not in tc_line:
            continue

        blocks.append({
            "index": idx_line,
            "timecode": tc_line,   # 이 필드는 절대 변경하지 않음
            "text": text,
        })
    return blocks


def blocks_to_srt(blocks: list[dict[str, str]]) -> str:
    """블록 리스트를 SRT 문자열로 조립합니다."""
    parts: list[str] = []
    for b in blocks:
        parts.append(f"{b['index']}\n{b['timecode']}\n{b['text']}")
    return "\n\n".join(parts) + "\n"


# ─── GPT 교정 ─────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
당신은 한국어 자막 교정 전문가입니다.

규칙:
1. 맞춤법 오류, 오탈자, 명백한 음성인식 오류만 교정합니다.
2. 사투리·방언·구어체 표현은 절대 수정하지 않습니다.
3. 의미가 불분명하더라도 추측해서 고치지 않습니다.
4. 변경이 필요 없는 항목은 반환하지 않습니다.
5. 응답은 반드시 아래 JSON 형식만 사용합니다:
   {"corrections": [{"index": "번호", "corrected_text": "교정된 텍스트"}]}
"""

_BATCH_SIZE = 50  # 한 번에 GPT에 전달할 최대 항목 수


def _call_gpt(client: Any, items: list[dict[str, str]]) -> list[dict[str, str]]:
    """
    GPT-4o에 텍스트 배치를 전달하고 교정 결과를 반환합니다.
    타임코드는 전달하지 않습니다.
    """
    numbered = "\n".join(
        f"[{b['index']}] {b['text']}" for b in items
    )

    user_message = (
        "다음 자막 항목들의 맞춤법·오탈자를 교정해 주세요. "
        "변경이 필요한 항목만 JSON으로 반환하세요.\n\n"
        + numbered
    )

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        response_format={"type": "json_object"},
        temperature=0.0,
    )

    raw = response.choices[0].message.content
    try:
        data = json.loads(raw)
        return data.get("corrections", [])
    except json.JSONDecodeError:
        return []


# ─── 메인 함수 ────────────────────────────────────────────────────────────────

def correct_subtitles(
    original_srt_path: str,
    output_dir: str | None = None,
    openai_client: Any = None,
) -> tuple[str, int, int]:
    """
    원본 SRT를 GPT-4o로 교정하고 corrected.srt를 저장합니다.

    Parameters
    ----------
    original_srt_path : str
        Whisper가 생성한 원본 SRT 파일 경로
    output_dir : str | None
        결과 저장 디렉터리
    openai_client : openai.OpenAI
        초기화된 OpenAI 클라이언트

    Returns
    -------
    tuple[str, int, int]
        (corrected_srt_path, 전체 줄 수, 교정된 줄 수)
    """
    if openai_client is None:
        import openai as _openai
        openai_client = _openai.OpenAI()

    src = Path(original_srt_path)
    if not src.exists():
        raise FileNotFoundError(f"SRT 파일을 찾을 수 없습니다: {original_srt_path}")

    dest_dir = Path(output_dir) if output_dir else src.parent
    dest_dir.mkdir(parents=True, exist_ok=True)

    srt_text = src.read_text(encoding="utf-8")
    blocks = parse_srt(srt_text)
    total_lines = len(blocks)

    # 인덱스별 블록 빠른 접근용 딕셔너리
    index_to_block: dict[str, dict[str, str]] = {b["index"]: b for b in blocks}

    # 배치 단위로 GPT 교정 요청
    all_corrections: list[dict[str, str]] = []
    for i in range(0, len(blocks), _BATCH_SIZE):
        batch = blocks[i : i + _BATCH_SIZE]
        corrections = _call_gpt(openai_client, batch)
        all_corrections.extend(corrections)

    # 교정 결과를 원본 블록에 적용 (타임코드 절대 변경 안 함)
    corrected_blocks: list[dict[str, str]] = []
    for correction in all_corrections:
        idx_str = str(correction.get("index", "")).strip()
        new_text = correction.get("corrected_text", "").strip()
        if idx_str in index_to_block and new_text:
            original_block = index_to_block[idx_str]
            corrected_block = {
                "index": original_block["index"],      # 원본 번호 유지
                "timecode": original_block["timecode"], # 타임코드 절대 불변
                "text": new_text,
            }
            corrected_blocks.append(corrected_block)

    corrected_count = len(corrected_blocks)

    # corrected.srt: 변경된 항목만 포함
    corrected_srt_content = blocks_to_srt(corrected_blocks) if corrected_blocks else ""

    stem = src.stem.replace("_original", "")
    corrected_path = dest_dir / (stem + "_corrected.srt")
    corrected_path.write_text(corrected_srt_content, encoding="utf-8")

    return str(corrected_path), total_lines, corrected_count
