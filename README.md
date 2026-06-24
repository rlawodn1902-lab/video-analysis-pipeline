# 영상 자동 분석 파이프라인

영상 파일을 업로드하면 기술 분석 · 음성인식 · 자막 교정 · 장면 분석 · 메타데이터 통합을 자동으로 수행하는 웹 애플리케이션입니다.

---

## 사전 요구사항

| 항목 | 버전 |
|------|------|
| Python | 3.10 이상 |
| FFmpeg | 시스템 PATH에 등록 필요 |
| CUDA (선택) | GPU 가속 Whisper 사용 시 |

### FFmpeg 설치 (Windows)

```powershell
# winget 사용
winget install Gyan.FFmpeg

# 또는 https://ffmpeg.org/download.html 에서 직접 다운로드
```

---

## 설치

```powershell
# 가상 환경 생성 (권장)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 의존성 설치
pip install -r requirements.txt
```

> Whisper 설치 중 `triton` 오류가 발생하면 무시해도 됩니다 (Windows에서는 CUDA 없이도 CPU로 동작).

---

## 환경 변수 설정

`.env.example` 파일을 복사해 `.env` 파일을 만들고 API 키를 입력합니다.

```powershell
copy .env.example .env
```

`.env` 파일을 열어 아래 값을 설정합니다:

```
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

---

## 실행

```powershell
python main.py
```

브라우저에서 `http://localhost:8000` 접속

---

## 사용 방법

1. 영상 파일을 드래그하거나 클릭해 선택합니다.
2. 장면 감지 민감도를 조절합니다 (기본 27.0, 낮을수록 민감).
3. **영상 분석 시작** 버튼을 클릭합니다.
4. 실시간 진행률을 확인하며 완료를 기다립니다.
5. 완료 후 3개 파일을 다운로드합니다.

---

## 출력 파일

| 파일 | 설명 |
|------|------|
| `{이름}_original.srt` | Whisper 원본 자막 (타임코드 수정 없음) |
| `{이름}_corrected.srt` | GPT-4o 교정 자막 (변경된 항목만 포함) |
| `{이름}_metadata.json` | 전체 분석 메타데이터 (기술 이슈, 장면 목록, 자막 통계) |

---

## 파이프라인 단계

```
1. 기술 분석    → 블랙 구간, 무음 구간, 프리즈 프레임, 소리 튐(spike) 검출
2. 오디오 추출  → FFmpeg → 16kHz 모노 WAV
3. Whisper STT → 로컬 medium 모델 음성인식 → original.srt
4. GPT 교정    → 오탈자·맞춤법 교정, 사투리 유지, 타임코드 절대 불변 → corrected.srt
5. 장면 감지   → PySceneDetect ContentDetector (민감도 조정 가능)
6. Vision 분석 → 각 장면 중앙 프레임 → GPT-4o Vision 한국어 설명
7. 메타데이터  → 모든 결과 통합 → metadata.json
```

---

## 주의사항

- **타임코드 수정 금지**: 원본/교정 SRT 모두 Whisper가 생성한 타임코드를 그대로 유지합니다.
- **사투리 보존**: GPT 교정 시 방언·구어체는 교정 대상에서 제외됩니다.
- **교정본 내용**: `corrected.srt`는 실제로 변경된 자막 항목만 포함합니다.
- Whisper medium 모델은 최초 실행 시 약 1.5GB가 자동 다운로드됩니다.
- 장편 영상은 Whisper STT 단계에서 시간이 소요될 수 있습니다.
