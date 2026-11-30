# PRD — 교통 위반 영상 검토 서비스

> 기준: 2026-11-30, 브랜치 `feature/review-dashboard`
> 팀원과 AI 코딩 도구가 이 문서만 읽고 작업을 시작할 수 있게 정리한 것입니다.
> 실행법·API·점수 산식의 상세는 [README.md](README.md), 작업 규칙 요약은 [AGENTS.md](AGENTS.md).

## 1. 배경

- 대학 창의학기제 팀 프로젝트 (4명, 10주).
- **원래 계획:** 운전자가 블랙박스 영상을 올리면 AI가 위반을 찾아 안전신문고에 자동 신고 (B2C).
- **바뀐 방향:** 이미 시민이 신고해 담당 공무원에게 쌓이는 영상을 AI가 분석해 **위반 클립 단위 케이스**로 만들고, 공무원이 대시보드에서 확인 후 처리하는 **검토 지원 서비스** (B2G).

## 2. 사용자와 목표

- **사용자:** 신고 영상을 검토하는 담당 공무원.
- **문제:** 영상이 많이 쌓여, 위반 장면을 찾고 판단해 처리하는 데 시간이 듭니다. (팀의 가정이며 현장 조사로 확인한 수치는 없음)
- **목표:** 위반 후보 구간을 클립으로 보여주고, 한 화면에서 확인·처리·기록하게 한다.
- **원칙:** AI 판정은 참고용이고 **최종 결정은 사람**이 한다.

### 핵심 흐름
영상 업로드 → 백그라운드 분석 → 케이스 등록 → 목록에서 선택 → 클립 확인 → 승인 / 반려 / 보류 → 이력·통계

## 3. 범위

| 포함 | 제외 |
|---|---|
| 신호위반, 깜빡이 미점등(반대쪽 포함) 차선변경 | 그 외 위반 유형 (정지선 위반 이륜차, 안전거리 미확보 등은 엔진에 없음) |
| 웹 대시보드 | 안전신문고 자동 신고 |
| 담당자 이름 입력 | 로그인·권한 |
| (여유가 있으면) Electron 래퍼 | Python/torch를 exe에 묶는 것 |

## 4. 기능 요구사항과 현재 상태

| ID | 기능 | 내용 | 상태 |
|---|---|---|---|
| F1 | 케이스 목록 | 유형·상태·지역·기간·검색 필터, 정렬 4종, 20건 페이지, URL 쿼리 유지, 7일 이상 대기 강조 | 구현 |
| F2 | 케이스 상세 | 영상 뷰어(속도·프레임 이동·구간 반복·마커·다운로드), 판정 정보, 같은 영상의 다른 클립 | 구현 |
| F3 | 처리 | 승인/반려/보류/대기로 되돌리기, 반려·보류 사유 필수, 이력, 메모 | 구현 |
| F4 | 통계 | KPI 4개, 유형·상태·일자·지역·시간대 차트, 지역×요일 히트맵, 필터 연동 | 구현 |
| F5 | 업로드·분석 | 업로드 → 백그라운드 분석(1개씩) → 진행률 폴링, 엔진 상태와 사유 표시 | 구현 (실제 위반 영상 검증 안 됨) |
| F6 | 예외 처리 | 서버 끊김, 영상 로딩 실패, 깨진 응답, 중단된 분석 정리 | 구현 |
| F7 | 시연 데이터 표시 | 더미 케이스를 목록·상세·통계에서 "시연"으로 구분 | 구현 |
| F8 | 로그인·권한 | | 미구현 |
| F9 | Electron 래퍼 | 백엔드를 자식 프로세스로 띄우고 로컬 주소 열기 | 미구현 |

## 5. 기술 스택

| 영역 | 사용 |
|---|---|
| 프론트 | Vite 5, React 18, react-router 6, Recharts 2, 순수 CSS (JavaScript, TypeScript 아님) |
| 백엔드 | FastAPI, uvicorn, SQLite (표준 `sqlite3`, ORM 없음) |
| AI 엔진 | Python, Ultralytics YOLO(`yolo11n`, `yolo11s`), ByteTrack, OpenCV, pandas, torch + 규칙 기반 판정 |
| 영상 | ffmpeg / ffprobe |
| 테스트 | pytest, `node --test`, Playwright |
| 배포 | FastAPI가 빌드된 화면 서빙, docker compose (빌드 검증 안 됨) |

## 6. 구조

```
turnsignal_app.py        AI 엔진 (AI 파트 소유, 대시보드 작업에서 수정 금지)
review-app/
  backend/
    main.py              API, 정적 화면 서빙
    db.py                SQLite 스키마 (videos, cases, history, memos)
    engine.py            엔진 어댑터 + 추정 점수 산식
    media.py             클립 fps 읽기
    seed.py              시연 데이터
    tests/, tools/bench.py
  frontend/src/
    api/client.js        서버 통신은 여기만
    pages/               CaseList, CaseDetail, Statistics, Upload
    components/          공통 UI
    hooks/               useFetch, useFilterParams, useActor
    lib/                 constants, format, aggregate
  tests/e2e.py           브라우저 E2E
```

### 데이터 모델 요약
- `cases`: 클립 1건 = 케이스 1건. `type` = `signal_violation` | `lane_change_no_signal`, `status` = `pending` | `approved` | `rejected` | `held`
- `videos`: 업로드 영상과 분석 상태 (`queued` | `running` | `done` | `error`)
- `history`, `memos`: 처리 이력과 메모·사유

### 엔진 연결 규약
`engine.py`는 `turnsignal_app.run(video, out_dir, cfg, progress=...)`의 반환값 `(res, outs, meta)`를 읽습니다.

- 차선변경 `res`: `frame, sec, id, dir, signal, shift, pulses, other_pulses, clip` (`signal`이 `OFF`, `WRONG_SIDE`인 것만 케이스)
- 신호위반 `meta['red_light']`: `frame, sec, id, rule, clip`
- `meta['fps']`, `out_dir/signal.csv`(`frame, state`)
- 클립 시작: 차선변경은 위반 4.5초 전, 신호위반은 3초 전 (마커 계산에 사용. 엔진이 바꾸면 `engine.py`도 수정)

## 7. 담당

| 파트 | 인원 | 내용 |
|---|---|---|
| AI | 2명 | 탐지·추적·위반 판정 엔진 |
| 프론트 | 김동건 | 목록·상세·처리 워크플로 |
| 프론트 | 고규민 | 통계·다운로드·통계 백엔드 API |

F4의 통계 필터·시간대 분포·히트맵은 2026-11-30에 AI 도구로 구현해 올렸습니다. **담당자(고규민)가 확인하고 이어받아야 합니다.**

## 8. 품질 기준과 검증 현황 (2026-11-30)

| 항목 | 결과 |
|---|---|
| E2E / pytest / 프론트 단위 | 35 / 11 / 6 통과 (Linux, Python 3.13) |
| 1만 건 응답 | 목록 12ms 이하, 통계 24ms (측정 환경 기준) |
| 실제 YOLO 모델 | 업로드→분석 완료 확인 (정지 사진 영상, 위반 0건) |
| 위반 케이스 경로 | YOLO 출력을 합성 궤적으로 바꿔 확인 (판정·클립 생성은 실제 엔진 코드) |
| **실제 블랙박스 위반 탐지** | **검증 안 됨** |
| Windows / Python 3.10, Docker 빌드 | 검증 안 됨 |

## 9. 알려진 한계 (발표·문서에서 숨기지 말 것)

- 이 브랜치 엔진의 검출률은 낮습니다 (저장소 README 기준 신호위반 약 12%, 차선변경 37~46%).
- 화면의 "신뢰도(추정)"는 규칙 점수이며 **검증된 확률이 아닙니다.**
- 업로드 케이스의 발생 일시는 **업로드 시각**, 지역은 업로드 때 고른 값입니다.
- 시연 데이터는 테스트 패턴 영상이며 실제 AI 분석 결과가 아닙니다.
- 로그인이 없으므로 외부에 공개된 서버로 띄우지 마세요.

## 10. 다음 할 일

| 순위 | 할 일 | 완료 기준 |
|---|---|---|
| P0 | 실제 블랙박스 영상 1~2개로 업로드 검증 | 케이스 등록, 클립 재생, 마커가 위반 순간과 맞음 |
| P0 | `improve-detection-accuracy` 브랜치의 새 엔진과 호환 확인 | 6절 연결 규약 대조, 필요하면 `engine.py` 수정, 새 모델 파일 포함 실행 |
| P0 | 발표 시나리오 리허설 (발표 PC에서) | 실행부터 처리·통계까지 끊김 없음 |
| P1 | Docker 이미지 빌드 확인 | `docker compose up --build` 성공 |
| P2 | 로그인·권한, Electron 래퍼 | |

> 새 엔진 브랜치(2026-11-29)는 아직 이 대시보드에 반영되지 않았고 호환 여부를 확인하지 않았습니다.

## 11. 실행 (Windows PowerShell)

PowerShell에서는 `&&` 대신 한 줄씩 실행합니다.

```powershell
# 터미널 1 — 백엔드
cd review-app\backend
$env:PYTHONUTF8="1"          # 한글 주석 때문에 구버전 pip 가 cp949 오류를 내는 것 방지
py -m pip install -r requirements.txt
py -m uvicorn main:app --reload --port 8000
```
```powershell
# 터미널 2 — 프론트
cd review-app\frontend
npm install
npm run dev                   # http://localhost:5173
```

- 시연 데이터 영상 생성에는 PATH의 `ffmpeg`가 필요합니다.
- 실제 분석: 저장소 루트에서 `py -m pip install -r requirements.txt`, `py -m pip install lap pyyaml`, 루트에 `yolo11n.pt`·`yolo11s.pt`를 둡니다.
- macOS/Linux 실행법은 [README.md](README.md).
