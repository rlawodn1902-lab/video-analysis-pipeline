"""
텔레그램 알림 모듈
분석 완료 또는 실패 시 봇 메시지를 전송합니다.
TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID 가 .env에 없으면 조용히 무시합니다.
"""
from __future__ import annotations

import os
import urllib.request
import urllib.parse
import json


def _send(text: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps({
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10):
            pass
    except Exception:
        pass  # 알림 실패는 파이프라인에 영향 없음


def notify_done(filename: str, scenes: int, total_lines: int, corrected_lines: int) -> None:
    text = (
        "✅ <b>영상 분석 완료</b>\n"
        f"📄 파일: <code>{filename}</code>\n"
        f"🎞️ 장면 수: {scenes}개\n"
        f"📝 자막: {total_lines}줄 중 {corrected_lines}줄 교정"
    )
    _send(text)


def notify_error(filename: str, error_msg: str) -> None:
    short = error_msg[:200] if len(error_msg) > 200 else error_msg
    text = (
        "❌ <b>영상 분석 실패</b>\n"
        f"📄 파일: <code>{filename}</code>\n"
        f"⚠️ 오류: <code>{short}</code>"
    )
    _send(text)
