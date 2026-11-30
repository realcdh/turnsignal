"""클립 영상 정보 읽기"""
import os
import shutil
import subprocess
from functools import lru_cache


@lru_cache(maxsize=2048)
def _probe(path, mtime):
    ff = shutil.which('ffprobe')
    if ff:
        try:
            out = subprocess.run([ff, '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=avg_frame_rate',
                                  '-of', 'default=nw=1:nk=1', path], capture_output=True, text=True, timeout=10).stdout
            num, _, den = out.strip().partition('/')
            fps = float(num) / float(den or 1)
            if fps > 0:
                return round(fps, 3)
        except (ValueError, ZeroDivisionError, OSError, subprocess.SubprocessError):
            pass
    try:
        import cv2
    except ImportError:
        return None
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return round(fps, 3) if fps > 0 else None


def clip_fps(path):
    """읽을 수 없으면 None (화면은 30fps 로 가정)"""
    if not path or not os.path.exists(path):
        return None
    return _probe(path, os.path.getmtime(path))
