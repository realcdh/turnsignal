#!/bin/bash
# 더블클릭 실행 (macOS). 맞는 Python(3.10~3.14)으로 가상환경을 만들고, 패키지가 없으면 설치부터 함
cd "$(dirname "$0")"
CHK='import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,14) else 1)'
if [ -x .venv/bin/python ] && ! .venv/bin/python -c "$CHK" 2>/dev/null; then
  echo "[알림] 기존 .venv 의 Python 버전이 맞지 않아 지우고 다시 만듭니다."; rm -rf .venv
fi
if [ ! -x .venv/bin/python ]; then
  echo "[처음 실행] 파이썬 가상환경 만드는 중..."
  for p in python3.12 python3.11 python3.13 python3.10 python3.14 python3; do
    command -v $p >/dev/null && $p -c "$CHK" 2>/dev/null && $p -m venv .venv && break
  done
  [ -x .venv/bin/python ] || { echo "맞는 Python 이 없습니다. https://www.python.org 에서 Python 3.12 설치 후 다시 실행하세요."; read -r; exit 1; }
fi
PKG="import gradio, ultralytics, torch, cv2, lap, imageio_ffmpeg"
if ! .venv/bin/python -c "$PKG" 2>/dev/null; then
  echo "[설치] 필요한 패키지 설치 중. 처음에는 5~10분 걸립니다 (약 2~3GB)..."
  .venv/bin/python -m pip install --upgrade pip
  if ! .venv/bin/python -m pip install --prefer-binary -r requirements.txt || ! .venv/bin/python -c "$PKG"; then
    echo "패키지 설치 실패. 인터넷 확인 후 다시 실행하면 이어서 설치합니다. 계속 실패하면 .venv 폴더 삭제 후 다시 실행."
    read -r; exit 1
  fi
fi
echo "프로그램 시작 - 브라우저가 열립니다 (안 열리면 http://127.0.0.1:7860). 끝내려면 이 창을 닫으세요."
.venv/bin/python gui_app.py
