@echo off
chcp 65001 > nul
rem 더블클릭 실행 (Windows). 맞는 Python(3.10~3.14, 64비트)으로 가상환경을 만들고, 패키지가 없으면 설치부터 함
cd /d "%~dp0"
set "CHK=import sys,struct; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,14) and struct.calcsize('P')==8 else 1)"
if not exist .venv\Scripts\python.exe goto mkvenv
.venv\Scripts\python -c "%CHK%" >nul 2>&1 && goto check
echo [알림] 기존 .venv 의 Python 버전이 맞지 않아 지우고 다시 만듭니다.
.venv\Scripts\python --version
rmdir /s /q .venv

:mkvenv
echo [처음 실행] 파이썬 가상환경 만드는 중...
for %%v in (3.12 3.11 3.13 3.10 3.14) do py -%%v -c "%CHK%" >nul 2>&1 && py -%%v -m venv .venv && goto check
py -3 -c "%CHK%" >nul 2>&1 && py -3 -m venv .venv && goto check
python -c "%CHK%" >nul 2>&1 && python -m venv .venv && goto check
echo.
echo 맞는 Python 이 없습니다. 지금 설치된 버전:
py --list 2>nul
python --version 2>nul
echo https://www.python.org/downloads/windows/ 에서 "Python 3.12.x - Windows installer (64-bit)" 를 받아
echo 설치 첫 화면에서 Add python.exe to PATH 체크 후 설치하고, 이 파일을 다시 실행하세요.
pause
exit /b 1

:check
.venv\Scripts\python -c "import gradio, ultralytics, torch, cv2, lap, imageio_ffmpeg" >nul 2>&1 && goto run
echo [설치] 필요한 패키지 설치 중. 처음에는 5~10분 걸립니다 (약 2~3GB)...
.venv\Scripts\python --version
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install --prefer-binary -r requirements.txt
if errorlevel 1 goto fail
.venv\Scripts\python -c "import gradio, ultralytics, torch, cv2, lap, imageio_ffmpeg" || goto fail

:run
echo 프로그램 시작 - 브라우저가 열립니다 (안 열리면 http://127.0.0.1:7860). 끝내려면 이 창을 닫으세요.
.venv\Scripts\python gui_app.py
pause
exit /b 0

:fail
echo.
echo 패키지 설치 실패. 인터넷 확인 후 다시 실행하면 이어서 설치합니다.
echo [WinError 126 / torch ... .dll 오류] Microsoft Visual C++ 재배포 패키지가 없는 것. 아래 파일을 받아 설치 후 다시 실행:
echo     https://aka.ms/vs/17/release/vc_redist.x64.exe
echo 계속 실패하면: 이 폴더의 .venv 폴더 삭제, Python 3.12 (64-bit) 설치 후 다시 실행. 그래도 안 되면 위 오류 화면을 찍어 보내 주세요.
pause
exit /b 1
