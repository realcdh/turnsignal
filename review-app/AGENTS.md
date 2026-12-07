# AI 코딩 도구용 작업 규칙

먼저 [PRD.md](PRD.md)(배경·범위·현황·다음 할 일)와 [README.md](README.md)(실행·API)를 읽고 기존 코드를 확인한 뒤 작업하세요.

## 지킬 것
- 작업 브랜치는 `feature/review-dashboard`. `main`은 수정하지 않습니다.
- 변경은 `review-app/` 안에서만. `turnsignal_app.py`, `gui_app.py` 등 엔진 파일은 수정하지 않고, 차이는 `backend/engine.py`에서 흡수합니다.
- 기존 API 경로·응답 형식을 유지합니다. 바꾸면 README의 API 표와 `frontend/src/api/client.js`를 함께 고칩니다.
- 화면 컴포넌트는 `fetch`를 직접 쓰지 않고 `api/client.js`를 거칩니다. 로딩·에러는 `useFetch`와 `States.jsx`를 따릅니다.
- 색·간격은 `styles.css`의 `:root` 변수와 `lib/constants.js`를 따릅니다. 위반 유형은 `TYPES` 한 곳에서 관리합니다.
- 검증하지 않은 것은 "검증 안 됨"으로 적습니다. 시연 데이터를 실제 AI 결과처럼 표현하지 않고, 낮은 검출률을 숨기지 않습니다.

## 변경 후 확인
```bash
cd review-app/backend && pip install -r requirements-dev.txt && python -m pytest tests
cd review-app/frontend && npm test && npm run build
python review-app/tests/e2e.py   # 두 서버 실행 중, 새 DATA_DIR, 엔진 없는 환경
```
새 기능에는 pytest 또는 E2E를 함께 추가합니다.
