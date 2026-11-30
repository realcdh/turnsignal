"""분석 엔진 어댑터

팀 AI 파트의 엔진(realcdh/turnsignal 의 turnsignal_app.py)을 그대로 호출해서
결과(events.csv / red_light.csv + 클립 mp4)를 '케이스' dict 목록으로 바꿔 준다.

엔진 위치: 환경변수 TURNSIGNAL_DIR (기본: 레포 루트 = review-app/backend 기준 ../..)
엔진이 없으면 available() 이 False → 업로드 분석은 막고, 시연용 더미 데이터(seed.py)만 사용.
"""
import csv
import importlib
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_DIR = os.environ.get('TURNSIGNAL_DIR', os.path.normpath(os.path.join(HERE, '..', '..')))

LANE_VERDICT = {'OFF': '깜빡이 미점등', 'WRONG_SIDE': '반대쪽 깜빡이'}

# 엔진은 신뢰도를 주지 않는다. 아래 점수는 엔진 결과에 있는 근거로 만든 '추정' 우선순위 점수이며
# 정답 데이터로 검증(보정)한 확률이 아니다. 화면에도 '추정'으로 표시한다.
BASE = {'OFF': 0.55, 'WRONG_SIDE': 0.50, 'RED_LINE': 0.50, 'RED_AWAY': 0.35}
# 시연 데이터(seed.py)용 대표값
CONFIDENCE = {'OFF': 0.80, 'WRONG_SIDE': 0.75, 'RED_LIGHT': 0.60}

RED_CLIP_PRE_SEC = 3.0   # 엔진 export_redlight 에 상수로 박혀 있는 클립 앞부분 길이


def _ramp(x, lo, hi):
    """lo 이하 0, hi 이상 1. 값이 없으면 0"""
    if x is None or x != x:
        return 0.0
    return min(1.0, max(0.0, (x - lo) / (hi - lo)))


def lane_score(signal, shift=None, pulses=None, other_pulses=None):
    """차선변경: 횡이동이 클수록(차선변경이 분명), 판정 방향의 점멸 근거가 뚜렷할수록 높다"""
    score = BASE[signal] + 0.20 * _ramp(abs(shift) if shift is not None else None, 0.8, 2.0)   # 단위: 차폭
    if pulses == 0:                      # 이동 방향 깜빡이에서 펄스가 한 번도 없음
        score += 0.10
    if signal == 'WRONG_SIDE':           # 반대쪽 점멸 횟수 (엔진 기준 최소 2회)
        score += 0.15 * _ramp(other_pulses, 2, 4)
    return round(min(score, 0.90), 2)


def red_score(rule, red_sec=None):
    """신호위반: 라인 통과(line)가 멀어짐 추정(away)보다 직접적. 적색이 오래 지속될수록 높다"""
    score = BASE['RED_AWAY' if rule == 'away' else 'RED_LINE'] + 0.25 * _ramp(red_sec, 0.0, 3.0)
    return round(score, 2)


def _red_run_frames(out_dir):
    """signal.csv(프레임별 신호) → 프레임마다 직전까지 적색이 이어진 프레임 수"""
    path = os.path.join(out_dir, 'signal.csv')
    runs, n = {}, 0
    if os.path.exists(path):
        with open(path, newline='') as f:
            for row in csv.DictReader(f):
                n = n + 1 if row['state'] == 'RED' else 0
                runs[int(row['frame'])] = n
    return runs


def _clip_marker(frame, fps, pre_sec):
    """클립 안에서 위반 순간(초). 영상 초반 위반은 클립 앞부분이 잘리므로 같은 식으로 계산"""
    f0 = max(0, int(frame - pre_sec * fps))
    return round((frame - f0) / fps, 2)


_tp = None


def _load():
    global _tp
    if _tp is not None:
        return _tp
    if not os.path.exists(os.path.join(ENGINE_DIR, 'turnsignal_app.py')):
        return None
    if ENGINE_DIR not in sys.path:
        sys.path.insert(0, ENGINE_DIR)
    try:
        _tp = importlib.import_module('turnsignal_app')   # torch/ultralytics 가 없으면 여기서 실패
    except Exception as e:                                 # noqa: BLE001
        print(f'[engine] 로드 실패: {e}')
        _tp = None
    return _tp


def status():
    """(사용 가능 여부, 안 되면 사유). import 만 되고 torch/모델 파일이 없는 경우도 '불가'로 본다."""
    tp = _load()
    if tp is None:
        return False, f'turnsignal_app.py 를 불러올 수 없습니다 (TURNSIGNAL_DIR={ENGINE_DIR})'
    missing = [m for m in ('torch', 'ultralytics') if importlib.util.find_spec(m) is None]
    if missing:
        return False, '패키지 미설치: ' + ', '.join(missing) + ' (엔진 requirements.txt 설치 필요)'
    absent = [os.path.basename(tp.CFG[k]) for k in ('yolo_weights', 'light_weights') if not os.path.exists(tp.CFG[k])]
    if absent:
        return False, '모델 파일 없음: ' + ', '.join(absent)
    return True, None


def available():
    return status()[0]


def _lane_desc(direction, verdict, sec):
    side = '우측' if direction == 'R' else '좌측'
    if verdict == 'WRONG_SIDE':
        return (f'영상 {sec:.1f}초 부근에서 차량이 {side} 차선으로 변경했으나 '
                f'반대쪽 방향지시등이 점등된 것으로 판정되었습니다.')
    return (f'영상 {sec:.1f}초 부근에서 차량이 {side} 차선으로 변경했으나 '
            f'변경 직전 4초 동안 방향지시등 점등이 확인되지 않았습니다.')


def _red_desc(sec):
    return (f'영상 {sec:.1f}초 부근에서 정지 신호(적색)임에도 차량이 정지선을 넘거나 '
            f'교차로 방향으로 출발한 것으로 판정되었습니다.')


def analyze(video_path, out_dir, progress=None):
    """영상 1개 분석 → 케이스 dict 목록. progress(0~1) 콜백 선택."""
    tp = _load()
    if tp is None:
        raise RuntimeError(f'분석 엔진을 찾을 수 없습니다 (TURNSIGNAL_DIR={ENGINE_DIR})')
    cfg = {**tp.CFG, 'overlay': True}
    res, _, meta = tp.run(video_path, out_dir, cfg, progress=progress)

    return to_cases(res, meta, out_dir, cfg)


def to_cases(res, meta, out_dir, cfg):
    """run() 반환값 → 케이스 dict 목록 (모델 없이 테스트할 수 있게 분리)"""
    fps = float(meta['fps'])
    lane_pre = cfg['sig_pre_sec'] + 0.5            # 엔진 export_event 와 같은 값
    red_runs = _red_run_frames(out_dir)

    cases = []
    for r in meta['red_light'].to_dict('records'):
        frame, sec = int(r['frame']), float(r['sec'])
        cases.append(dict(type='signal_violation', t_sec=sec, vehicle_id=int(r['id']), verdict='적색 신호 위반',
                          direction=None,
                          confidence=red_score(r.get('rule'), red_runs[frame] / fps if frame in red_runs else None),
                          description=_red_desc(sec), clip_path=os.path.abspath(r['clip']),
                          clip_start=_clip_marker(frame, fps, RED_CLIP_PRE_SEC)))
    if len(res):
        for r in res[res.signal.isin(list(LANE_VERDICT))].to_dict('records'):
            sec, sig = float(r['sec']), r['signal']
            cases.append(dict(type='lane_change_no_signal', t_sec=sec, vehicle_id=int(r['id']),
                              verdict=LANE_VERDICT[sig], direction=r['dir'],
                              confidence=lane_score(sig, r.get('shift'), r.get('pulses'), r.get('other_pulses')),
                              description=_lane_desc(r['dir'], sig, sec), clip_path=os.path.abspath(r['clip']),
                              clip_start=_clip_marker(int(r['frame']), fps, lane_pre)))
    return cases
