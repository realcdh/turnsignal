"""
차선 변경 차량 탐지 + 방향지시등(깜빡이) 점등 판정 (단일 파일)
=================================================================
입력 : 주행(블랙박스) 영상
출력 : 차선을 바꾼 모든 차량의 클립(.mp4, 디버그 오버레이 포함) + 대표 사진(.jpg) + events.csv
       각 이벤트마다 이동 방향 쪽 깜빡이 ON / OFF / 반대쪽(WRONG) / 비상등(HAZARD) / 관측 부족(UNKNOWN) 판정

파이프라인
  1) YOLO(COCO) + ByteTrack 으로 차량 탐지·추적
  2) 횡위치 d = (차 뒷면 중심 x - 소실점 x) / 차 뒷면 폭   [단위: 차폭]
     - 거리와 무관(가까운 차·먼 차 모두 같은 척도), 차선 도색이 흐려도 동작
     - 옆면이 보이는 가까운 차는 박스 중심이 안쪽으로 쏠리므로 '뒷면' 폭(≈높이×1.25)으로 보정
     - 소실점은 내 차로 좌/우 차선의 교점(없으면 화면 중앙)
  3) d 가 앞뒤 2.5초 사이에 1차폭 이상 이동 = 차선 변경 이벤트
     내 차가 차로를 바꾼 경우(차선 좌표 급변 또는 주변 차들이 같은 방향으로 동시에 이동)는 제외
  4) 깜빡이: 차량 박스 왼/오른쪽 절반의 '호박색' 픽셀 비율 신호에서
     0.35~1.6초 간격으로 반복되는 펄스가 2회 이상이면 점등
     (호박색 = R>140, G-B 와 R-G 가 모두 큼. 붉은 미등·흰 차체는 G≈B 라 제외됨)
  5) 신호위반 (traffic_violation_yolo11 노트북 방식 통합)
     - 같은 스캔에서 COCO 'traffic light' 도 탐지 → 켜진 램프 HSV 색으로 RED/YELLOW/GREEN
     - 가장 앞(램프 1칸이 가장 큰) 차량 신호등 하나만 사용, 보행자 신호등(2구)은 비율로 제외
     - 신호등 평행 라인: y = 신호등 하단 + 램프 1칸(px) × rl_offset_lamps (카메라가 움직여도 따라감)
     - 차량 접지점(박스 하단 중앙)이 라인 아래 → 위로 넘는 순간 신호가 RED 면 신호위반

실행
  pip install ultralytics lap opencv-python pandas numpy pyyaml gradio
  python turnsignal_app.py --video 주행영상.mp4 --out outputs           # 이벤트 클립 저장
  python turnsignal_app.py --video 주행영상.mp4 --out outputs --debug   # + 전체 디버그 영상
  python turnsignal_app.py --gui                                         # 웹 GUI

알려진 한계
  - 직선·완만한 곡선 도로 가정 (급커브·교차로 회전 중에는 소실점이 틀어져 d 가 흔들림)
  - 깜빡이는 뒷면이 보이는 차만 판정 (마주 오는 차·측면만 보이는 차는 신뢰 낮음)
  - 역광·과노출로 램프가 하얗게 날아가면 OFF 로 나올 수 있음
"""
import argparse
import json
import os
import shutil
import subprocess
import time

import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))   # 모델 가중치는 프로젝트 폴더 것을 사용 (실행 위치와 무관, 다운로드 없음)

# ──────────────────────────────────────────────────────────────
# 설정값 (시간 단위는 초 → fps 로 환산하므로 영상 fps 와 무관)
# ──────────────────────────────────────────────────────────────
CFG = dict(
    # 탐지·추적
    yolo_weights=os.path.join(HERE, 'yolo11s.pt'), imgsz=1280, classes=[2, 3, 5, 7],  # car, motorcycle, bus, truck. 신호등도 같은 모델로 탐지
    conf=0.1,                  # 추적기에 넘기는 차량 탐지 최소 점수 (= ByteTrack 약한 탐지 기준). 0.25 면 약한 탐지로 궤적을 잇는 단계가 꺼짐
    tracker='bytetrack',
    tracker_args=dict(match_thresh=0.9, new_track_thresh=0.15, track_high_thresh=0.15),   # 저fps·빠른 이륜차: 프레임 간 박스가 덜 겹쳐도(IoU 0.1) 같은 차로 이음. AI Hub 5fps 표본 검출 15% → 23%
    track_buffer_sec=3.0,
    rider_merge=os.environ.get('TS_RIDER', '0') == '1',   # 사람(탑승자) 박스를 이륜차 박스에 합쳐 추적 (시험 중)
    track_match_scale=2.0,     # 짝지을 때 박스를 이 배율로 키워 IoU 계산 (5fps 기준, fps 가 높으면 비례해 1 에 가깝게).
                               # 5fps 에서 빠른 이륜차는 프레임 사이 박스가 안 겹쳐 궤적이 안 생김. 놓친 이륜차 추적 26% → 52%,
                               # 신호위반 교차검증 57% → 61% (보류셋 71% 유지, 오탐 감소)
    # 기록 필터
    edge_px=3,                 # 화면 테두리에 닿은 박스 제외 (잘린 박스는 위치가 틀림)
    min_w_ratio=0.035,         # 화면 폭의 3.5% 보다 좁은 (먼) 차 제외 (작으면 d 잡음이 큼)
    track_edge_sec=0.2,        # 궤적 처음·끝 이 시간은 박스가 불안정해 제외 (0.5 → 0.2: 짧게 보이는 차도 후보로)
    max_area_ratio=0.5,        # 화면 절반 이상 박스 제외 (보닛 오탐)
    # 차선 (소실점 추정·내 차 차로 변경 감지용)
    roi_top=0.62, roi_bot=0.93,
    lane_alpha=0.2,
    # 횡위치
    rear_aspect=1.25,          # 뒷면 폭 ≈ 박스 높이 × 이 값 (옆면 보이는 차 보정)
    smooth_sec=0.7,            # d 이동 중앙값 평활 창
    split_jump=0.8,            # 한 프레임에 d 가 이만큼 튀면 ID 스위칭 → 궤적 분리
    max_gap_sec=0.5,           # 이보다 오래 끊기면 궤적 분리
    # 차선 변경
    half_win_sec=2.5,          # 변경 시점 앞뒤로 이만큼 떨어진 구간끼리 비교
    min_half_win_sec=0.4,      # 궤적이 짧으면 위 간격을 이 값까지 줄여서 비교 (끼어드는 차는 3초쯤만 보이는 경우가 많음)
    level_sec=1.0,             # 비교 구간 길이 (짧은 궤적은 궤적 길이의 1/6 까지 줄임)
    min_shift=0.2,             # 후보 최소 횡이동 (차폭 단위, 차로 1개 ≈ 2차폭). 넉넉히 뽑고 아래 학습 모델이 거름
    cross_margin=0.2, cross_min_shift=0.2,   # 경계를 양쪽으로 이만큼 넘고 이만큼 이동했으면 이동량이 작아도 인정
    # 후보 채점 모델 (train_lane_model.py). AI Hub 진로변경위반 교차검증(보류셋 제외), 다른 차 이벤트 9건/100클립 수준에서
    #   위반차 검출: 규칙 42% → 모델 60% → 짧은 궤적까지 후보(위 0.4초 창) 67% → 이륜차 추적 개선 후 68%
    #   → 후보 문턱 완화(min_shift 0.2, track_edge_sec 0.2) 72% → 궤적 길이 특징 73% (보류셋 66% → 75%)
    #   → 흰 실선 분할(lane_seg.pt)로 실선을 넘은 궤적도 후보, 궤적 단위 채점 87% (다른 차 궤적 10/100클립, 위반 없는 클립 오신고 8.8% 이하)
    lane_model=os.path.join(HERE, 'lane_model.json'), lane_threshold=0.47,
    lane_seg=os.path.join(HERE, 'lane_seg.pt'),   # 흰 실선 분할 U-Net (train_lane_seg.py). 파일이 없으면 가로 이동 후보만
    geo_seg=os.path.join(HERE, 'geo_seg.pt'),     # 교차로·횡단보도·정지선 분할 U-Net (train_geo_seg.py). 없으면 신호위반 지오 특징이 0
    ego_pad_sec=3.0,           # 내 차 차로 변경 전후 이 시간 동안 이벤트 무시
    ego_follow_ratio=0.6,      # 다른 차들이 같은 방향으로 이 비율 이상 같이 움직이면 내 차 이동으로 판단
    # 깜빡이
    sig_pre_sec=4.0, sig_post_sec=1.0,   # 차선을 넘는 순간 기준 판정 창
    sig_min_sec=2.0,           # 판정 창 안에서 차가 이보다 짧게 보였으면 OFF 대신 UNKNOWN (근거 부족)
    amber_min=0.05,            # 호박색 점수(상위 1% 픽셀 평균) 최소치. 이하 = 꺼짐
    blink_min_period=0.35, blink_max_period=1.6,   # 법규상 분당 60~120회 ≈ 0.5~1.0초, 여유 포함
    min_pulses=2, min_pulse_sec=0.1,
    # 신호위반
    light_class=9,             # COCO traffic light
    light_cnn=os.path.join(HERE, 'light_cnn.pt'),   # 신호등 색 CNN. 파일이 없으면 HSV 규칙. AI Hub 신호 판정 정답률 HSV 79.8% → CNN 91.5%
    light_conf=0.05,           # 신호등은 작아서 낮은 임계값. AI Hub 표본 탐지율 n 모델 54% → s 모델 88%
    light_scan_conf=0.02,      # 스캔은 이 값으로 넉넉히 기록하고 판정 때 light_conf 로 거름 (재스캔 없이 조정)
    rl_offset_lamps=14.0,      # 라인 y = 신호등 하단 + 램프 1칸(px) × 이 값 (설치 높이 약 5m ÷ 램프 약 0.38m)
    rl_min_aspect=2.25,        # 차량 신호등 최소 비율(긴 변÷짧은 변). 보행자 신호등(세로 2구) 제외
    rl_lamp_aspect=1.6,        # 이보다 정사각형에 가까운 박스 = 켜진 램프 하나만 잡힌 것(야간 번짐·낮 원거리). 램프 1칸으로 사용
    rl_smooth_sec=0.6,         # 신호 판정 다수결 창 (5fps 에서도 3프레임. AI Hub 신호 정답률 77.2% → 78.0%)
    rl_hold_sec=0.5,           # 신호등이 안 보여도 직전 신호·라인 유지
    rl_line_alpha=0.3,         # 라인 y EMA
    # 신호위반 판정: 빨간불 동안의 움직임(멀어짐·작아짐·옆이동·라인 대비 위치 등)을 학습 모델로 채점
    #   AI Hub 신호위반 2019클립 + 정상(진로변경) 1375클립. 시험 보류셋(448클립, 학습·기준값 선택에 안 씀): 검출 71%, 다른 차 10대/100클립, 정상 오탐 0/114
    #   교차검증(보류셋 제외): 검출 61%, 다른 차 10대/100클립, 정상 클립 오탐 1.9%
    rl_model=os.path.join(HERE, 'rl_model.json'), rl_threshold=0.63,   # 봉인 시험셋을 빼고 교차검증에서, 이전 오탐 수준(다른 차 10대/100클립·정상 2%) 안에서 검출 최대
    rl_top_threshold=1.0,      # 빨간불 구간의 1등 차는 이 점수만 넘어도 위반 (빨간 3구 신호등이 rl_top_min_red3 개 이상 보일 때). 1.0 = 끔
    rl_top_min_red3=1.0, rl_phase_gap_sec=3.0,   # 빨간불 구간: 이 시간 이하로 끊긴 빨간불은 한 구간
    rl_min_red_sec=0.3,        # 이 시간 넘게 빨간불이 겹친 움직임만
    rl_win_sec=12.0, rl_win_step_sec=3.0,   # 긴 궤적은 이 길이 구간으로 나눠 채점 (학습 클립 길이 5~12초)
    rl_min_h_ratio=0.02,       # 화면 높이의 이 비율보다 낮은 박스 제외 (신호등·표지판을 차로 오인한 것)
    # 출력
    clip_post_sec=2.0,
    overlay=True,              # False 면 클립·사진을 바운딩박스 등 표시 없이 원본으로 저장 (clips_plain/)
)


# ──────────────────────────────────────────────────────────────
# 차선 검출 (고전 CV)
# ──────────────────────────────────────────────────────────────
def lane_mask(frame, top, bot):
    hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
    mask = cv2.bitwise_or(cv2.inRange(hls, (0, 200, 0), (180, 255, 255)),        # 흰색
                          cv2.inRange(hls, (15, 30, 100), (35, 204, 255)))       # 노란색
    h, w = mask.shape
    yb, yt = int(h * bot), int(h * top)
    roi = np.zeros_like(mask)
    cv2.fillPoly(roi, np.array([[(int(w * .05), yb), (int(w * .45), yt), (int(w * .55), yt), (int(w * .98), yb)]]), 255)
    return cv2.bitwise_and(mask, roi)


def detect_ego_lanes(frame, top, bot):
    """내 차로 (왼쪽선, 오른쪽선). 각 선은 x = a*y + b 의 (a, b). 못 찾으면 None"""
    m = lane_mask(frame, top, bot)
    segs = cv2.HoughLinesP(cv2.Canny(m, 50, 150), 1, np.pi / 180, 20, minLineLength=20, maxLineGap=100)
    if segs is None:
        return None, None
    w = m.shape[1]
    left, right = [], []
    for x1, y1, x2, y2 in np.asarray(segs).reshape(-1, 4):
        if y1 == y2:
            continue
        slope = (x2 - x1) / (y2 - y1)
        if abs(slope) > 3:
            continue
        if slope < 0 and max(x1, x2) < w * .55:
            left.append((x1, y1, x2, y2))
        elif slope > 0 and min(x1, x2) > w * .45:
            right.append((x1, y1, x2, y2))

    def fit(g):
        if not g:
            return None
        return np.polyfit([v for s in g for v in (s[1], s[3])], [v for s in g for v in (s[0], s[2])], 1)
    return fit(left), fit(right)


def _nan2(v):
    return v if v is not None else (np.nan, np.nan)


# ──────────────────────────────────────────────────────────────
# 깜빡이 신호
# ──────────────────────────────────────────────────────────────
def amber_map(crop):
    """픽셀별 호박색 점수 0~1. 켜진 깜빡이: H≈10~16, G-B≈40+, R-G≈40+ / 붉은 미등: G≈B / 흰 차체: R≈G≈B"""
    c = crop.astype(np.float32)
    b, g, r = c[..., 0], c[..., 1], c[..., 2]
    return np.clip(g - b - 15, 0, 60) * np.clip(r - g - 15, 0, 60) * (r > 140) / 3600.0


def amber_sides(frame, box, top=0.01):
    """박스 왼쪽/오른쪽 절반에서 호박색 점수 상위 1% 픽셀 평균 (좌우 3% 는 배경이라 제외).
    램프는 차 뒷면의 1~3% 정도라 절반 전체 평균을 내면 희석됨 → 상위 픽셀만 봄 (켜짐 ≈0.3~1, 꺼짐 ≈0)"""
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[1] < 6:
        return np.nan, np.nan
    a = amber_map(crop)
    w = a.shape[1]
    m = max(1, int(w * .03))

    def topmean(x):
        x = x.ravel()
        k = max(3, int(len(x) * top))
        return float(np.partition(x, len(x) - k)[-k:].mean()) if len(x) > k else float(x.mean())
    return topmean(a[:, m:w // 2]), topmean(a[:, w // 2:w - m])


def blink_test(sig, fps, cfg=CFG):
    """호박색 비율 시계열에서 규칙적인 펄스(깜빡임) 찾기"""
    s = pd.Series(np.asarray(sig, float)).interpolate(limit_direction='both').fillna(0).to_numpy()
    out = dict(blink=False, pulses=0, period=np.nan, peak=round(float(s.max()) if len(s) else 0.0, 4))
    if len(s) < fps:
        return out
    lo, hi = np.percentile(s, 10), s.max()
    if hi < cfg['amber_min'] or hi - lo < cfg['amber_min']:
        return out
    on = s > lo + 0.3 * (hi - lo)
    gap = max(1, int(round(cfg['min_pulse_sec'] * fps)))      # 켜짐 중간의 짧은 끊김(압축 잡음) 메우기
    on = cv2.morphologyEx(on.astype(np.uint8)[None], cv2.MORPH_CLOSE, np.ones((1, gap + 1), np.uint8))[0] > 0
    edges = np.diff(np.r_[0, on.astype(int), 0])
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    keep = (ends - starts) >= max(1, int(round(cfg['min_pulse_sec'] * fps)))
    starts = starts[keep]
    per = np.diff(starts) / fps
    good = per[(per >= cfg['blink_min_period']) & (per <= cfg['blink_max_period'])]
    out.update(pulses=int(len(starts)), period=round(float(np.median(good)), 2) if len(good) else np.nan)
    regular = len(good) >= 1 and len(good) >= 0.6 * len(per)
    if len(good) >= 2:
        regular &= good.std() / good.mean() < 0.4
    out['blink'] = bool(len(starts) >= cfg['min_pulses'] and regular)
    return out


# ──────────────────────────────────────────────────────────────
# 신호등 색 · 신호등 평행 라인 (신호위반)
# ──────────────────────────────────────────────────────────────
def classify_light_color(crop, min_ratio=0.03):
    """신호등 crop(BGR)에서 켜진 램프(채도·밝기 높음) 색. 빨강+녹색 화살표 동시 점등은 직진 기준 RED"""
    if crop is None or crop.size == 0 or min(crop.shape[:2]) < 4:
        return 'UNKNOWN'
    h, s, v = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    lit = (s >= 70) & (v >= 140)
    counts = {'RED': int((lit & ((h <= 10) | (h >= 160))).sum()),
              'YELLOW': int((lit & (h >= 15) & (h <= 35)).sum()),
              'GREEN': int((lit & (h >= 40) & (h <= 95)).sum())}      # LED 초록은 청록빛(H≈80~95)
    min_px = max(3, min_ratio * crop.shape[0] * crop.shape[1])
    if counts['RED'] >= min_px:
        return 'RED'
    best = max(counts, key=counts.get)
    return best if counts[best] >= min_px else 'UNKNOWN'


LIGHT_CLASSES = ['RED', 'YELLOW', 'GREEN', 'UNKNOWN']   # UNKNOWN = 꺼짐·신호등 아님(터널 등·후미등·간판)


def light_crop(frame, box, size=48):
    """신호등 박스 주변 15% 여유를 두고 잘라 비율 유지한 채 size×size 로 (빈 곳 검정)"""
    x1, y1, x2, y2 = box[:4]
    w, h = x2 - x1, y2 - y1
    x1, y1 = int(max(0, x1 - .15 * w)), int(max(0, y1 - .15 * h))
    x2, y2 = int(min(frame.shape[1], x2 + .15 * w)), int(min(frame.shape[0], y2 + .15 * h))
    out = np.zeros((size, size, 3), np.uint8)
    c = frame[y1:y2, x1:x2]
    if c.size == 0:
        return out
    k = size / max(c.shape[:2])
    c = cv2.resize(c, (max(1, round(c.shape[1] * k)), max(1, round(c.shape[0] * k))), interpolation=cv2.INTER_AREA)
    oy, ox = (size - c.shape[0]) // 2, (size - c.shape[1]) // 2
    out[oy:oy + c.shape[0], ox:ox + c.shape[1]] = c
    return out


def light_net():
    """신호등 색 분류 CNN (약 6만 파라미터). 입력 48×48 BGR"""
    import torch.nn as nn

    def blk(i, o):
        return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU()]
    return nn.Sequential(*blk(3, 16), nn.MaxPool2d(2), *blk(16, 32), nn.MaxPool2d(2), *blk(32, 64), nn.MaxPool2d(2),
                         *blk(64, 64), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, len(LIGHT_CLASSES)))


class LightClassifier:
    """학습된 신호등 색 CNN (light_cnn.pt, train_light_cnn.py 로 학습). 없으면 HSV 규칙(classify_light_color)"""
    def __init__(self, path):
        import torch
        self.torch, self.net = torch, light_net()
        self.net.load_state_dict(torch.load(path, map_location='cpu'))
        self.net.eval()

    def __call__(self, crops):
        if not len(crops):
            return []
        x = self.torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float() / 255
        with self.torch.no_grad():
            return [LIGHT_CLASSES[i] for i in self.net(x).argmax(1).tolist()]


SEG_W, SEG_H = 640, 360        # 실선 분할 입력 크기


def solid_net(out=1):
    """흰 실선 분할 U-Net (약 190만 파라미터, train_lane_seg.py 로 학습. out = 출력 채널 수, train_geo_seg.py 는 3). 입력 RGB 0~1, 높이·너비 16의 배수"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def cb(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                             nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))

    class UNet(nn.Module):
        def __init__(s, ch=(16, 32, 64, 128, 256)):
            super().__init__()
            s.enc = nn.ModuleList([cb(3 if i == 0 else ch[i - 1], c) for i, c in enumerate(ch)])
            s.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, 2) for i in range(len(ch) - 1)])
            s.dec = nn.ModuleList([cb(ch[i] * 2, ch[i]) for i in range(len(ch) - 1)])
            s.out = nn.Conv2d(ch[0], out, 1)
            s.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            s.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(s, x):
            x, f = (x - s.mean) / s.std, []
            for i, e in enumerate(s.enc):
                x = e(x if i == 0 else F.max_pool2d(x, 2))
                f.append(x)
            for i in reversed(range(len(s.up))):
                x = s.dec[i](torch.cat([s.up[i](x), f[i]], 1))
            return s.out(x)
    return UNet()


def seg_input(frame):
    """BGR 원본 → 분할 입력 (SEG_H×SEG_W RGB uint8, 아래로 8px 복제 패딩해 높이 368 = 16의 배수)"""
    im = cv2.resize(frame, (SEG_W, SEG_H), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    return np.pad(im, ((0, (-SEG_H) % 16), (0, 0), (0, 0)), mode='edge')


def mask_lines(prob, W, H, thr=0.5, min_area=150):
    """분할 확률 → 실선 폴리라인 목록 (원본 해상도 좌표). 연결 요소마다 4px 간격 행의 가운데 x"""
    n, lab, st, _ = cv2.connectedComponentsWithStats((prob > thr).astype(np.uint8), connectivity=8)
    out = []
    for c in range(1, n):
        y0, h = st[c, cv2.CC_STAT_TOP], st[c, cv2.CC_STAT_HEIGHT]
        if st[c, cv2.CC_STAT_AREA] < min_area or (h < 6 and st[c, cv2.CC_STAT_WIDTH] < 12):
            continue
        pts = [(np.median(xs), y) for y in range(y0, y0 + h, 4) for xs in [np.flatnonzero(lab[y] == c)] if len(xs)]
        if len(pts) >= 2:
            out.append(np.array(pts, float) * [W / SEG_W, H / SEG_H])
    return out


def mask_cols(prob, thr=0.5, min_area=100):
    """지오 확률 맵 (3, SEG_H, SEG_W) → (3, 2, 64) float16: 채널마다 면적 min_area px 미만 연결요소를 지운 마스크의
    가로 64칸별 최상단·최하단 y / H, 없으면 nan"""
    out = np.full((3, 2, 64), np.nan, np.float16)
    for c in range(3):
        n, lab, st, _ = cv2.connectedComponentsWithStats((prob[c] > thr).astype(np.uint8), connectivity=8)
        keep = np.zeros(n, bool)
        keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area
        col = keep[lab].reshape(SEG_H, 64, SEG_W // 64).any(2)             # (H, 64)
        ok = col.any(0)
        out[c, 0, ok] = col.argmax(0)[ok] / SEG_H
        out[c, 1, ok] = (SEG_H - 1 - col[::-1].argmax(0)[ok]) / SEG_H
    return out


class SolidSeg:
    """프레임 묶음 → 프레임별 실선 폴리라인. out=3 이면 지오 분할(교차로·횡단보도·정지선) → 프레임별 mask_cols"""
    def __init__(self, path, out=1):
        import torch
        self.torch, self.dev, self.net, self.out = torch, _device(), solid_net(out), out
        self.net.load_state_dict(torch.load(path, map_location='cpu'))
        self.net.to(self.dev).eval()

    def __call__(self, frames, W, H):
        if not len(frames):
            return []
        x = self.torch.from_numpy(np.stack([seg_input(f) for f in frames])).to(self.dev).permute(0, 3, 1, 2).float() / 255
        with self.torch.no_grad():
            p = self.torch.sigmoid(self.net(x))[:, :, :SEG_H].cpu().numpy()
        return [mask_lines(q[0], W, H) for q in p] if self.out == 1 else [mask_cols(q) for q in p]


def light_aspect(box):
    w, h = box[2] - box[0], box[3] - box[1]
    return max(w, h) / max(min(w, h), 1.0)


def lamp_size_px(box, cfg=CFG):
    """램프 1칸 크기 = 긴 변 ÷ 램프 개수(긴 변÷짧은 변 반올림, 최소 3구). 가로/세로·3구/4구 공통.
    정사각형에 가까운 박스는 켜진 램프 하나만 잡힌 것 → 박스 자체가 램프 1칸"""
    w, h = box[2] - box[0], box[3] - box[1]
    if light_aspect(box) < cfg['rl_lamp_aspect']:
        return max(w, h)
    return max(w, h) / max(3, int(round(light_aspect(box))))


def is_vehicle_light(L, cfg=CFG):
    """차량 신호등 후보: 가로·세로 3구 이상, 또는 켜진 램프 하나. 세로로 긴 2구(보행자 신호등)는 제외"""
    a, w, h = light_aspect(L[:4]), L[2] - L[0], L[3] - L[1]
    if a >= cfg['rl_min_aspect'] or w >= h:
        return True
    return a < cfg['rl_lamp_aspect'] and L[4] != 'UNKNOWN'


def select_light(lights, cfg=CFG):
    """가장 앞(램프 1칸이 가장 큰) 차량 신호등 1개.
    우선순위: 켜진 3구 이상 > 켜진 램프 하나(가로등 번짐과 헷갈림) > 꺼진 것(옆을 향한 신호등 등)"""
    c = [L for L in lights if is_vehicle_light(L, cfg)]
    lit = [L for L in c if L[4] != 'UNKNOWN']
    multi = [L for L in lit if light_aspect(L[:4]) >= cfg['rl_lamp_aspect']]
    pool = multi or lit or c
    ch = max(pool, key=lambda L: lamp_size_px(L[:4], cfg)) if pool else None
    red = [L for L in c if L[4] == 'RED']        # 빨강 우선: 야간에 가로등·번짐을 기준으로 골라 빨간불을 놓치던 것.
    if red and (ch is None or ch[4] != 'RED') and len(red) > sum(L[4] == 'GREEN' for L in multi):   # 초록 3구가 더 많으면 그대로
        return max(red, key=lambda L: lamp_size_px(L[:4], cfg))
    return ch


def content_area(frame, thr=40):
    """레터박스 검은 여백을 뺀 실제 영상 영역"""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rows, cols = np.where(g.max(axis=1) > thr)[0], np.where(g.max(axis=0) > thr)[0]
    if not len(rows) or not len(cols):
        return 0, 0, frame.shape[1], frame.shape[0]
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


# ──────────────────────────────────────────────────────────────
# 1회 스캔: 추적 + 차선 + 호박색 신호
# ──────────────────────────────────────────────────────────────
BG_HZ = 5.0                    # 신호위반 특징은 이 간격으로 솎아 계산 (학습 영상이 5fps. 24~30fps 영상도 같은 조건이 되게)


def bg_step(fps):
    return max(1, int(round(fps / BG_HZ)))


class BgMotion:
    """배경(차량 밖) 특징점으로 잰 화면 움직임: 직전 기준 프레임 → 지금의 2×3 유사변환 (카메라 흔들림·내 차 이동)"""
    def __init__(self, width=640):
        self.width, self.prev, self.boxes = width, None, []

    def update(self, frame, boxes):
        k = self.width / frame.shape[1]
        g = cv2.cvtColor(cv2.resize(frame, (self.width, int(frame.shape[0] * k))), cv2.COLOR_BGR2GRAY)
        M = None if self.prev is None else self._affine(self.prev, g, self.boxes, k)
        self.prev, self.boxes = g, boxes
        return M

    @staticmethod
    def _affine(p0, c0, boxes, k):
        h, w = p0.shape
        mask = np.full(p0.shape, 255, np.uint8)
        mask[:int(.12 * h)] = 0                    # 위아래 자막·보닛
        mask[int(.86 * h):] = 0
        for x1, y1, x2, y2 in boxes:
            mask[max(0, int(y1 * k) - 2):int(y2 * k) + 2, max(0, int(x1 * k) - 2):int(x2 * k) + 2] = 0
        pts = cv2.goodFeaturesToTrack(p0, 400, .01, 6, mask=mask)
        cell, keep = {}, []
        for q in [] if pts is None else pts[:, 0]:  # 한 곳(간판 등)에 몰리지 않게 격자별 8개까지
            c = (int(q[0] // (w / 8)), int(q[1] // (h / 6)))
            cell[c] = cell.get(c, 0) + 1
            if cell[c] <= 8:
                keep.append(q)
        if len(keep) < 12:
            return None
        f = np.array(keep, np.float32)[:, None]
        lk = dict(winSize=(21, 21), maxLevel=4)
        q, st, _ = cv2.calcOpticalFlowPyrLK(p0, c0, f, None, **lk)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(c0, p0, q, None, **lk)
        ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(f - back, axis=2)[:, 0] < 1.5)
        M = cv2.estimateAffinePartial2D(f[ok], q[ok], ransacReprojThreshold=2.0, maxIters=1000)[0] if ok.sum() >= 10 else None
        if M is not None:
            M = M.copy()
            M[:, 2] /= k
        return M


def video_bg(video, df, fps):
    """영상 전체의 배경 움직임 {기준 프레임: 변환}. 배경 움직임이 없는 예전 scan.pkl 로 학습할 때 사용"""
    step, bg, out, i = bg_step(fps), BgMotion(), {}, 0
    by = {f: g[['x1', 'y1', 'x2', 'y2']].to_numpy() for f, g in df.groupby('frame')}
    cap = cv2.VideoCapture(video)
    while True:
        ok, frame = cap.read()
        if not ok:
            return out
        if i % step == 0:
            out[i] = bg.update(frame, by.get(i, []))
        i += 1


def video_meta(video):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise FileNotFoundError(f'영상을 열 수 없음: {video}')
    meta = dict(fps=cap.get(cv2.CAP_PROP_FPS) or 30.0, W=int(cap.get(3)), H=int(cap.get(4)),
                n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    return meta


def _tracker(buffer, cfg=CFG, fps=BG_HZ):
    import yaml
    import ultralytics
    from ultralytics.utils import IterableSimpleNamespace
    from ultralytics.trackers.byte_tracker import BYTETracker
    name = cfg['tracker']
    c = yaml.safe_load(open(os.path.join(os.path.dirname(ultralytics.__file__), 'cfg', 'trackers', name + '.yaml')))
    c.update(track_buffer=buffer, **cfg['tracker_args'])
    t = BYTETracker(IterableSimpleNamespace(**c))
    k = 1 + (cfg['track_match_scale'] - 1) * min(1.0, BG_HZ / fps)
    if k > 1:
        t.get_dists = lambda tracks, dets: _wide_dists(t, tracks, dets, k)
    return t


def _wide_dists(t, tracks, dets, k):
    """박스를 중심 기준 k 배로 키운 IoU 거리 (+ 점수 반영). 첫 연결·새 궤적 확정 단계에 쓰임"""
    from ultralytics.trackers.utils import matching
    if not tracks or not dets:
        return np.zeros((len(tracks), len(dets)))

    def grow(b):
        c, h = (b[:, :2] + b[:, 2:]) / 2, (b[:, 2:] - b[:, :2]) / 2 * k
        return np.hstack([c - h, c + h])
    A, B = grow(np.array([x.xyxy for x in tracks])), grow(np.array([x.xyxy for x in dets]))
    iw = np.clip(np.minimum(A[:, None, 2], B[None, :, 2]) - np.maximum(A[:, None, 0], B[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(A[:, None, 3], B[None, :, 3]) - np.maximum(A[:, None, 1], B[None, :, 1]), 0, None)
    i = iw * ih
    area = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    d = 1 - i / (area(A)[:, None] + area(B)[None] - i + 1e-9)
    return matching.fuse_score(d, dets) if t.args.fuse_score else d


def _device():
    import torch
    if torch.cuda.is_available():
        return 0
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


def _merge_riders(b):
    """탑승자(사람) 박스를 아래쪽이 겹치는 이륜차 박스에 합치고 사람 박스는 버림 (보행자는 추적 안 함)"""
    from ultralytics.engine.results import Boxes
    d = b.data.copy()
    cls = d[:, -1]
    for m in np.flatnonzero(cls == 3):
        x1, y1, x2, y2 = d[m, :4]
        for p in np.flatnonzero(cls == 0):
            px1, py1, px2, py2 = d[p, :4]
            if x1 <= (px1 + px2) / 2 <= x2 and y1 <= py2 <= y2 + 0.2 * (y2 - y1):
                d[m, :4] = min(x1, px1), min(y1, py1), max(x2, px2), max(y2, py2)
    return Boxes(d[cls != 0], b.orig_shape)


def scan_video(video, out_dir, cfg=CFG, progress=None):
    """차량·신호등을 모델 1개로 한 번에 탐지하고 차량만 추적기에 넣음.
    탐지 임계값(conf)을 추적기의 약한 탐지 기준(track_low_thresh)까지 내려 줘야
    흐린·가려진 프레임(야간 이륜차 등)에서도 기존 궤적이 이어짐. 새 궤적은 new_track_thresh 이상에서만 시작"""
    from ultralytics import YOLO
    meta = video_meta(video)
    rows, raw, ema, lights = [], [], [], []
    L = R = None
    tracker = _tracker(max(1, int(round(cfg['track_buffer_sec'] * meta['fps']))), cfg, meta['fps'])
    bg, step, meta['bg'] = BgMotion(), bg_step(meta['fps']), {}
    cnn = LightClassifier(cfg['light_cnn']) if cfg['light_cnn'] and os.path.exists(cfg['light_cnn']) else None
    seg = SolidSeg(cfg['lane_seg']) if cfg['lane_seg'] and os.path.exists(cfg['lane_seg']) else None
    geo = SolidSeg(cfg['geo_seg'], 3) if cfg.get('geo_seg') and os.path.exists(cfg['geo_seg']) else None
    meta['solid'], meta['geo'], seg_buf = {}, {}, []

    def flush(buf):
        fs, ks = [f for _, f in buf], [k for k, _ in buf]
        if seg:
            meta['solid'].update(zip(ks, seg(fs, meta['W'], meta['H'])))
        if geo:
            meta['geo'].update(zip(ks, geo(fs, meta['W'], meta['H'])))
    lc = cfg['light_class']
    results = YOLO(cfg['yolo_weights']).predict(
        source=video, classes=cfg['classes'] + ([0] if cfg['rider_merge'] else []) + [lc], conf=min(cfg['conf'], cfg['light_scan_conf']),
        imgsz=cfg['imgsz'], device=_device(), stream=True, verbose=False)
    a = cfg['lane_alpha']
    for i, r in enumerate(results):
        frame = r.orig_img
        if i == 0:
            meta['area'] = content_area(frame)
        l, rr = detect_ego_lanes(frame, cfg['roi_top'], cfg['roi_bot'])
        raw.append([*_nan2(l), *_nan2(rr)])
        L = L if l is None else (l if L is None else (1 - a) * L + a * l)
        R = R if rr is None else (rr if R is None else (1 - a) * R + a * rr)
        ema.append([*_nan2(L), *_nan2(R)])
        n_row = len(rows)
        b = r.boxes.cpu().numpy()
        is_light = b.cls == lc
        veh = b[~is_light & (b.conf >= cfg['conf'])]
        for t in tracker.update(_merge_riders(veh) if cfg['rider_merge'] else veh, frame):
            box = t[:4].tolist()
            rows.append((i, int(t[4]), int(t[6]), *box, *amber_sides(frame, box)))
        if i % step == 0:
            meta['bg'][i] = bg.update(frame, [r_[3:7] for r_ in rows[n_row:]])
            if seg or geo:                         # 실선·지오 분할도 5Hz 로 (학습 영상과 같은 간격), 16장씩 묶어 실행
                seg_buf.append((i, frame))
                if len(seg_buf) == 16:
                    flush(seg_buf)
                    seg_buf = []
        lb = [[max(0, int(round(v))) for v in box] for box in b.xyxy[is_light].tolist()]
        lc_ = b.conf[is_light].tolist()
        if cnn:                                    # 판정에 쓰는 점수 이상만 CNN (낮은 점수 박스는 기록만)
            use = [k for k, cf in enumerate(lc_) if cf >= cfg['light_conf']]
            st = dict(zip(use, cnn([light_crop(frame, lb[k]) for k in use])))
        for k, ((x1, y1, x2, y2), cf) in enumerate(zip(lb, lc_)):
            state = st.get(k, 'UNKNOWN') if cnn else classify_light_color(frame[y1:y2, x1:x2])
            lights.append((i, x1, y1, x2, y2, state, round(cf, 3)))
        if progress and i % 25 == 0:
            progress(min(i / max(meta['n'], 1), 1.0))
    if seg_buf:
        flush(seg_buf)
    meta['n'] = len(raw)
    df = pd.DataFrame(rows, columns=['frame', 'id', 'cls', 'x1', 'y1', 'x2', 'y2', 'L', 'R'])
    meta['lights'] = pd.DataFrame(lights, columns=['frame', 'x1', 'y1', 'x2', 'y2', 'state', 'conf'])
    return df, np.array(raw, float).reshape(-1, 4), np.array(ema, float).reshape(-1, 4), meta


# ──────────────────────────────────────────────────────────────
# 횡위치 d
# ──────────────────────────────────────────────────────────────
def vanishing_x(lanes_raw, meta, cfg=CFG):
    """프레임별 소실점 x: 좌/우 차선 교점의 이동 중앙값, 없으면 화면 중앙"""
    W, fps = meta['W'], meta['fps']
    aL, bL, aR, bR = lanes_raw.T
    with np.errstate(all='ignore'):
        yv = (bR - bL) / (aL - aR)
        vx = aL * yv + bL
    vx[~((vx > .3 * W) & (vx < .7 * W) & (yv < meta['H'] * cfg['roi_top']))] = np.nan
    s = pd.Series(vx).rolling(int(6 * fps) | 1, center=True, min_periods=max(1, int(fps))).median()
    fill = np.nanmedian(vx) if np.isfinite(vx).sum() >= fps else W / 2
    return s.fillna(fill).to_numpy()


def add_lateral(df, vx, meta, cfg=CFG):
    W, H, fps = meta['W'], meta['H'], meta['fps']
    d = df.copy()
    w, h = d.x2 - d.x1, d.y2 - d.y1
    wr = np.minimum(w, cfg['rear_aspect'] * h)
    v = vx[d.frame.to_numpy(int)]
    # 옆면이 보이는 쪽 반대편이 뒷면 → 화면 왼쪽 차는 박스 오른쪽, 오른쪽 차는 박스 왼쪽이 뒷면
    xr = np.where((d.x1 + d.x2) / 2 < v, d.x2 - wr / 2, d.x1 + wr / 2)
    d['vx'], d['d'] = v, (xr - v) / wr
    e = cfg['edge_px']
    d['ok'] = ((d.x1 > e) & (d.x2 < W - e) & (d.y2 < H - e) & (w >= cfg['min_w_ratio'] * W)
               & (w * h < cfg['max_area_ratio'] * W * H))
    t = d[d.ok].sort_values(['id', 'frame']).copy()
    jump = t.groupby('id').d.diff().abs() > cfg['split_jump']
    gap = t.groupby('id').frame.diff() > cfg['max_gap_sec'] * fps
    t['seg'] = (jump | gap).groupby(t.id).cumsum()
    edge_n = int(cfg['track_edge_sec'] * fps)
    g = t.groupby(['id', 'seg']).frame
    t = t[(t.frame - g.transform('min') >= edge_n) & (g.transform('max') - t.frame >= edge_n)].copy()
    k = max(1, int(round(cfg['smooth_sec'] * fps))) | 1
    t['ds'] = t.groupby(['id', 'seg']).d.transform(lambda s: s.rolling(k, center=True, min_periods=1).median())
    return d, t


# ──────────────────────────────────────────────────────────────
# 내 차의 차로 변경 구간
# ──────────────────────────────────────────────────────────────
def ego_lane_changes(lanes_raw, meta, cfg=CFG):
    """내 차가 차선을 넘는 순간 = 차선이 화면 중앙(차로 안 내 위치 c≈0 또는 1)을 지나거나,
    한쪽 끝(c<0.2)에 붙었다가 2초 안에 반대쪽(c>0.8)으로 뒤바뀜 (넘고 나면 좌/우선 배정이 바뀜).
    넘는 동안엔 양쪽 선이 동시에 잡히지 않으므로 한쪽 선 + 평소 차로 폭으로 c 를 계산"""
    W, H, fps = meta['W'], meta['H'], meta['fps']
    yb = H * cfg['roi_bot']
    aL, bL, aR, bR = lanes_raw.T
    xl, xr = aL * yb + bL, aR * yb + bR
    both = np.isfinite(xl) & np.isfinite(xr)
    if both.sum() < fps:
        return []
    lw = np.median((xr - xl)[both])
    cl, cr = (W / 2 - xl) / lw, 1 - (xr - W / 2) / lw
    center = (np.abs(cl) < .08) | (np.abs(cr - 1) < .08)
    low = pd.Series(((cl < .2) | (cr < .2)).astype(int))
    high = pd.Series(((cl > .8) | (cr > .8)).astype(int))
    n = int(2 * fps) | 1
    flip = ((low.rolling(n, center=True, min_periods=1).max() > 0)
            & (high.rolling(n, center=True, min_periods=1).max() > 0)).to_numpy()
    hit = center | (flip & ((low | high).to_numpy() > 0))
    pad = int(cfg['ego_pad_sec'] * fps)
    out = []
    for f in np.flatnonzero(hit):
        if out and f - pad <= out[-1][1]:
            out[-1] = (out[-1][0], int(f + pad))
        else:
            out.append((int(f - pad), int(f + pad)))
    return out


def _in_ego(f, ego):
    return any(a <= f <= b for a, b in ego)


# ──────────────────────────────────────────────────────────────
# 차선 변경 이벤트
# ──────────────────────────────────────────────────────────────
def find_events(t, meta, ego, cfg=CFG):
    fps = meta['fps']
    T, L0 = int(cfg['half_win_sec'] * fps), max(2, int(cfg['level_sec'] * fps))
    cand = []
    for (tid, seg), g in t.groupby(['id', 'seg']):
        f, ds = g.frame.to_numpy(), g.ds.to_numpy()
        n = len(ds)
        Lw = max(2, min(L0, n // 6))             # 짧은 궤적(짧은 클립·늦게 잡힌 차)은 비교 구간·간격을 줄여서라도 봄
        Tk = min(T, (n - 1) // 2 - Lw)
        if Tk < cfg['min_half_win_sec'] * fps:
            continue
        ks = np.arange(Tk + Lw, n - Tk - Lw)
        bef = np.array([np.median(ds[k - Tk - Lw:k - Tk]) for k in ks])
        aft = np.array([np.median(ds[k + Tk:k + Tk + Lw]) for k in ks])
        delta = aft - bef
        # 이동량이 min_shift 에 못 미쳐도 차로 경계(d=±1,±3)를 여유 있게 넘었으면 인정 (클립이 변경 도중에 시작·끝나는 경우)
        m = cfg['cross_margin']
        crossed = np.zeros(len(ks), bool)
        for bd in (-3, -1, 1, 3):
            crossed |= ((bef < bd - m) & (aft > bd + m)) | ((bef > bd + m) & (aft < bd - m))
        score = np.where(crossed & (np.abs(delta) >= cfg['cross_min_shift']), np.maximum(np.abs(delta), cfg['min_shift']), np.abs(delta))
        used = np.zeros(len(ks), bool)
        while True:
            dd = np.where(used, 0, score)
            j = int(dd.argmax())
            if dd[j] < cfg['min_shift']:
                break
            k = ks[j]
            mid = (bef[j] + aft[j]) / 2
            lo, hi = k - Tk, k + Tk
            cross = lo + int(np.argmin(np.abs(ds[lo:hi + 1] - mid)))   # 중간값을 지나는 순간 = 차선을 넘는 순간
            cand.append(dict(id=int(tid), seg=int(seg), frame=int(f[cross]), sec=round(f[cross] / fps, 1),
                             start=int(f[lo]), end=int(f[hi]), d_before=round(float(bef[j]), 2),
                             d_after=round(float(aft[j]), 2), shift=round(float(delta[j]), 2),
                             dir='R' if delta[j] > 0 else 'L'))
            used |= np.abs(ks - k) <= 2 * Tk + Lw
    ev = pd.DataFrame(cand)
    if ev.empty:
        return ev
    # 천천히 바꾸는 차는 같은 방향 이벤트 두 개로 쪼개짐 → 구간이 이어지면 하나로 병합
    ev = ev.sort_values(['id', 'seg', 'frame']).reset_index(drop=True)
    merged = []
    for _, e in ev.iterrows():
        p = merged[-1] if merged else None
        if p is not None and (p['id'], p['seg'], p['dir']) == (e['id'], e['seg'], e['dir']) and e['start'] <= p['end'] + T:
            p.update(end=e['end'], d_after=e['d_after'], shift=round(e['d_after'] - p['d_before'], 2))
        else:
            merged.append(e.to_dict())
    # 차선을 넘는 순간: 차로 경계(d = ±1, ±3 … 차로 1개 ≈ 2차폭)를 지나는 프레임, 경계가 없으면 중간값
    for p in merged:
        g = t[(t.id == p['id']) & (t.seg == p['seg']) & t.frame.between(p['start'], p['end'])]
        lo, hi = sorted((p['d_before'], p['d_after']))
        bounds = [b for b in (-5, -3, -1, 1, 3, 5) if lo < b < hi]
        target = min(bounds, key=lambda b: abs(b - (lo + hi) / 2)) if bounds else (lo + hi) / 2
        f = int(g.frame.iloc[int(np.argmin(np.abs(g.ds.to_numpy() - target)))])
        p.update(frame=f, sec=round(f / fps, 1))
    ev = pd.DataFrame(merged)
    ev['ego'] = ev.frame.apply(lambda f0: _in_ego(f0, ego))
    # 같은 시간대에 다른 차들도 같은 방향으로 움직였으면 = 내 차가 움직인 것. 두 가지로 봄:
    #  - 차폭 단위(d): 내 차가 옆으로 이동하면 모든 차의 d 가 같이 변함 (크기 절반 미만 먼 차는 잡음이 커서 제외)
    #  - 픽셀 단위: 내 차가 살짝 회전하면 모든 차가 화면에서 같은 픽셀만큼 밀림 (먼 차일수록 d 로는 크게 부풀려짐)
    rw = lambda g: np.minimum(g.x2 - g.x1, cfg['rear_aspect'] * (g.y2 - g.y1)).median()
    follow = []
    for _, e in ev.iterrows():
        a, b = e.start - L0, e.end + L0
        me = t[(t.id == e.id) & t.frame.between(a, b)]
        w_ev, px_ev = (me.x2 - me.x1).median(), abs(e['shift']) * rw(me)
        others = t[(t.id != e.id) & t.frame.between(a, b)]
        moved, moved_px = [], []
        for _, g in others.groupby(['id', 'seg']):
            if g.frame.min() > a + L0 or g.frame.max() < b - L0:
                continue
            m = (g.ds.iloc[-L0:].median() - g.ds.iloc[:L0].median()) * np.sign(e['shift'])
            moved_px.append(m * rw(g))
            if (g.x2 - g.x1).median() >= 0.5 * w_ev:
                moved.append(m)
        r = cfg['ego_follow_ratio']
        follow.append((len(moved) >= 1 and np.mean(np.array(moved) > r * abs(e['shift'])) > 0.5)
                      or (len(moved_px) >= 1 and np.mean(np.array(moved_px) > r * px_ev) > 0.5))
    ev['ego'] |= np.array(follow, bool)
    return ev


LANE_FEATURES = ['shift', 'd_before', 'd_after', 'absb', 'absa', 'bw', 'bh', 'y2', 'wgrow', 'ystd', 'dsn', 'xc', 'ego',
                 'n_o', 'o_follow', 'o_med', 'tlen']


def lane_features(ev, t, meta):
    """차선 변경 후보별 특징: 이동 방향 기준 전후 위치, 박스 크기·높이, 다가옴, 흔들림, 같은 시간대 다른 차들의 이동"""
    W, H = meta['W'], meta['H']
    rows = []
    for _, e in ev.iterrows():
        sg = np.sign(e['shift'])
        tr = t[(t.id == e.id) & (t.seg == e.seg)]
        w = tr[tr.frame.between(e.start, e.end)]
        o = t[(t.id != e.id) & t.frame.between(e.start, e.end)]
        om = np.array([(g.ds.iloc[-1] - g.ds.iloc[0]) * sg for _, g in o.groupby(['id', 'seg']) if len(g) >= 3])
        bw = w.x2 - w.x1
        rows.append(dict(shift=abs(e['shift']), d_before=e.d_before * sg, d_after=e.d_after * sg, absb=abs(e.d_before),
                         absa=abs(e.d_after), bw=(bw / W).median(), bh=((w.y2 - w.y1) / H).median(), y2=(w.y2 / H).median(),
                         wgrow=np.log(bw.iloc[-1] / bw.iloc[0]) if len(w) > 1 else 0,
                         ystd=(w.y2 / H).diff().std() if len(w) > 2 else 0, dsn=(w.d - w.ds).abs().median(),
                         xc=(((w.x1 + w.x2) / 2 - w.vx) / W).median(), ego=float(e.ego), n_o=len(om),
                         o_follow=np.mean(om > 0.5 * abs(e['shift'])) if len(om) else 0, o_med=np.median(om) if len(om) else 0,
                         tlen=len(tr) / meta['fps']))
    return pd.DataFrame(rows, columns=LANE_FEATURES, index=ev.index)


def _signed_dx(px, py, p):
    """점의 폴리라인 대비 가로 부호 거리(px, 오른쪽 +). 선의 y 범위 밖은 끝 선분을 80px 까지 연장, 그 밖은 nan"""
    o = np.argsort(p[:, 1])
    ys, xs = p[o, 1], p[o, 0]
    if ys[-1] - ys[0] < 8 or py < ys[0] - 80 or py > ys[-1] + 80:
        return np.nan
    if py < ys[0]:
        x = xs[0] + (xs[1] - xs[0]) / max(ys[1] - ys[0], 1e-6) * (py - ys[0]) if ys[1] > ys[0] else xs[0]
    elif py > ys[-1]:
        x = xs[-1] + (xs[-1] - xs[-2]) / max(ys[-1] - ys[-2], 1e-6) * (py - ys[-1]) if ys[-1] > ys[-2] else xs[-1]
    else:
        x = np.interp(py, ys, xs)
    return px - x


SOLID_FEATURES = ['has_x', 'n_x', 'x_q', 'x_nb', 'x_na', 'x_db', 'x_da', 's_min', 's_0', 's_1', 's_rng', 's_net', 's_frac',
                  'flip', 'slope', 'bw', 'bh', 'y2', 'bwx', 'y2x', 'tlen', 'wgrow', 'xc', 'cls', 'in_t', 'd_rng', 'd_net',
                  'n_lines']


def solid_tracks(d_all, t, meta):
    """궤적별 실선 특징: 차 뒷면 가운데와 가장 가까운 흰 실선 사이 가로 거리(차폭 단위)가 부호를 바꾸면 실선을 넘은 것.
    5Hz 로 솎은 프레임에서 계산 (학습 영상과 같은 간격). cross_frame·cross_dir = 가장 뚜렷한 교차"""
    W, H, S = meta['W'], meta['H'], meta.get('solid', {})
    step = bg_step(meta['fps'])
    d = d_all[(d_all.frame % step == 0) & (d_all.x1 > 3) & (d_all.x2 < W - 3) & (d_all.y2 < H - 3)
              & ((d_all.x2 - d_all.x1) >= 0.015 * W)].sort_values(['id', 'frame'])
    rows = []
    for tid, g in d.groupby('id'):
        if len(g) < 4:
            continue
        fr, w, h, y2 = g.frame.to_numpy(), (g.x2 - g.x1).to_numpy(), (g.y2 - g.y1).to_numpy(), g.y2.to_numpy()
        wr = np.minimum(w, 1.25 * h)
        xr = np.where((g.x1 + g.x2).to_numpy() / 2 < g.vx.to_numpy(), g.x2.to_numpy() - wr / 2, g.x1.to_numpy() + wr / 2)
        s, slope = np.full(len(g), np.nan), np.full(len(g), np.nan)
        for i in range(len(g)):
            best = None
            for p in S.get(fr[i], []):
                v = _signed_dx(xr[i], y2[i], p)
                if np.isfinite(v) and (best is None or abs(v) < abs(best[0])):
                    best = (v, abs(p[-1, 0] - p[0, 0]) / max(abs(p[-1, 1] - p[0, 1]), 1))
            if best:
                s[i], slope[i] = best[0] / wr[i], best[1]
        ok = np.isfinite(s)
        tt = t[t.id == tid]
        r = dict(id=int(tid), bw=np.median(w) / W, bh=np.median(h) / H, y2=np.median(y2) / H, tlen=len(g) * step / meta['fps'],
                 wgrow=np.log(w[-1] / w[0]), xc=np.median((g.x1 + g.x2) / 2 - g.vx) / W, cls=float(g.cls.iloc[0]),
                 in_t=float(len(tt) > 0), d_rng=np.ptp(tt.ds) if len(tt) else 0,
                 d_net=abs(tt.ds.iloc[-1] - tt.ds.iloc[0]) if len(tt) else 0, s_frac=ok.mean(),
                 n_lines=np.mean([len(S.get(f, [])) for f in fr]), cross_frame=-1, cross_dir='')
        k = len(g) // 2
        if ok.sum() < 4:                           # 실선 거리를 못 구해도 궤적은 남김 (가로 이동 후보로 채점)
            rows.append(dict(r, has_x=0.0, n_x=0, x_q=0, x_nb=0, x_na=0, x_db=0, x_da=0, flip=0.0, bwx=w[k] / W, y2x=y2[k] / H))
            continue
        ii = np.flatnonzero(ok)
        sm = pd.Series(s[ii]).rolling(3, center=True, min_periods=1).median().to_numpy()
        cr = np.flatnonzero((np.sign(sm[1:]) != np.sign(sm[:-1])) & (np.abs(sm[1:]) < 1.0) & (np.abs(sm[:-1]) < 1.0)
                            & (np.diff(fr[ii]) <= 5 * step))
        best = None
        for c in cr:                               # 교차 전후로 같은 쪽에 머문 프레임 수 + 깊이가 큰 교차
            b, a_ = sm[max(0, c - 4):c + 1], sm[c + 1:c + 6]
            nb, na = int(np.sum(np.sign(b) == np.sign(sm[c]))), int(np.sum(np.sign(a_) == np.sign(sm[c + 1])))
            q = min(nb, na) + min(np.abs(b).max(), np.abs(a_).max())
            if best is None or q > best[0]:
                best = (q, c, nb, na, np.abs(b).max(), np.abs(a_).max())
        if best:
            k = ii[best[1]]
            r.update(cross_frame=int(fr[ii[best[1] + 1]]), cross_dir='R' if sm[best[1] + 1] > sm[best[1]] else 'L')
        rows.append(dict(r, has_x=float(best is not None), n_x=len(cr), x_q=best[0] if best else 0, x_nb=best[2] if best else 0,
                         x_na=best[3] if best else 0, x_db=best[4] if best else 0, x_da=best[5] if best else 0,
                         s_min=np.abs(sm).min(), s_0=abs(sm[0]), s_1=abs(sm[-1]), s_rng=np.ptp(sm), s_net=abs(sm[-1] - sm[0]),
                         flip=float(np.sign(np.median(sm[:3])) != np.sign(np.median(sm[-3:]))), slope=np.nanmedian(slope),
                         bwx=w[k] / W, y2x=y2[k] / H))
    return pd.DataFrame(rows, columns=['id', 'cross_frame', 'cross_dir'] + SOLID_FEATURES)


TRACK_FEATURES = ['has_e'] + ['e_' + c for c in LANE_FEATURES] + SOLID_FEATURES


def lane_tracks(ev, d_all, t, meta):
    """궤적 단위 후보 표: 실선 특징 + 그 궤적의 가로 이동 후보(find_events) 중 이동이 가장 큰 것의 특징.
    후보 = 가로 이동 후보가 있거나 실선을 넘은 궤적. ev_idx = 그 이동 후보의 ev 행 번호 (없으면 -1)"""
    x = solid_tracks(d_all, t, meta)
    if len(ev):
        f = lane_features(ev, t, meta).add_prefix('e_').assign(id=ev.id.to_numpy(), ev_idx=ev.index, has_e=1.0)
        f = f.sort_values('e_shift').drop_duplicates('id', keep='last')
        x = x.merge(f, on='id', how='left')
    x = x.reindex(columns=list(x.columns) + [c for c in TRACK_FEATURES + ['ev_idx'] if c not in x], fill_value=np.nan)
    x['has_e'], x['ev_idx'] = x.has_e.fillna(0), x.ev_idx.fillna(-1).astype(int)
    return x[(x.has_e > 0) | (x.has_x > 0)].reset_index(drop=True)


def lane_scores(x, cfg=CFG):
    m = _model(cfg['lane_model'])
    return rl_score(x[m['features']].fillna(0).to_numpy(float), m)


def lane_events(ev, x, t, meta, cfg=CFG):
    """기준 이상 궤적 → 깜빡이 판정용 이벤트. 가로 이동 후보가 있으면 그것을, 없으면 실선을 넘은 순간으로 만듦"""
    fps, T, rows = meta['fps'], int(cfg['half_win_sec'] * meta['fps']), []
    for _, r in x[x.score >= cfg['lane_threshold']].iterrows():
        if r.ev_idx >= 0:
            e = ev.loc[r.ev_idx].to_dict()
        else:
            f = int(r.cross_frame)
            g = t[t.id == r.id]
            near = g.iloc[(g.frame - f).abs().argsort()[:1]] if len(g) else g
            b, a_ = g[g.frame.between(f - T, f)].ds, g[g.frame.between(f, f + T)].ds
            e = dict(id=int(r.id), seg=int(near.seg.iloc[0]) if len(near) else 0, frame=f, sec=round(f / fps, 1),
                     start=max(0, f - T), end=f + T, d_before=round(float(b.median()), 2) if len(b) else np.nan,
                     d_after=round(float(a_.median()), 2) if len(a_) else np.nan, shift=np.nan, dir=r.cross_dir, ego=False)
        rows.append(dict(e, score=r.score))
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────
# 깜빡이 판정
# ──────────────────────────────────────────────────────────────
def judge(df, ev, meta, cfg=CFG):
    fps = meta['fps']
    rows = []
    for _, e in ev.iterrows():
        a, b = e.frame - int(cfg['sig_pre_sec'] * fps), e.frame + int(cfg['sig_post_sec'] * fps)
        g = df[(df.id == e.id) & df.frame.between(a, b)].drop_duplicates('frame').set_index('frame')
        g = g.reindex(range(int(a), int(b) + 1))
        mv, op = ('R', 'L') if e.dir == 'R' else ('L', 'R')
        bm, bo = blink_test(g[mv], fps, cfg), blink_test(g[op], fps, cfg)
        seen = g[mv].notna().sum() / fps          # 차가 실제로 보인 시간
        signal = ('HAZARD' if bm['blink'] and bo['blink'] else 'ON' if bm['blink']
                  else 'WRONG_SIDE' if bo['blink'] else 'OFF' if seen >= cfg['sig_min_sec'] else 'UNKNOWN')
        rows.append({**e.to_dict(), 'signal': signal, 'pulses': bm['pulses'], 'period': bm['period'],
                     'amber_peak': bm['peak'], 'other_pulses': bo['pulses']})
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────
# 신호위반 판정
# ──────────────────────────────────────────────────────────────
def signal_timeline(lights, meta, cfg=CFG):
    """프레임별 (신호, 기준 신호등 박스, 라인 y). 다수결 안정화 + 잠깐 안 보이면 직전 값 유지"""
    n, fps = meta['n'], meta['fps']
    area = meta.get('area', (0, 0, meta['W'], meta['H']))
    k = max(1, int(round(cfg['rl_smooth_sec'] * fps)))
    hold = int(round(cfg['rl_hold_sec'] * fps))
    if 'conf' in lights:
        lights = lights[lights.conf >= cfg['light_conf']]
    by = {f: list(g[['x1', 'y1', 'x2', 'y2', 'state']].itertuples(index=False, name=None))
          for f, g in lights.groupby('frame')} if len(lights) else {}
    state, box, line = ['UNKNOWN'] * n, [None] * n, np.full(n, np.nan)
    hist, miss_s, miss_l, y, s, b = [], 0, 0, np.nan, 'UNKNOWN', None
    for i in range(n):
        ch = select_light(by.get(i, []), cfg)
        obs = ch[4] if ch else 'UNKNOWN'
        if obs == 'UNKNOWN':
            miss_s += 1
            if miss_s > hold:
                s, hist = 'UNKNOWN', []
        else:
            miss_s = 0
            hist = (hist + [obs])[-k:]
            s = max(reversed(hist), key=hist.count)    # 동률이면 최근 관측 (set 순서는 실행마다 달라짐)
        tol = 3                                    # 화면 가장자리에 잘린 신호등은 라인 기준에서 제외
        ok = ch is not None and ch[0] > area[0] + tol and ch[1] > area[1] + tol and ch[2] < area[2] - tol
        if ok:
            miss_l, b = 0, ch
            yy = ch[3] + cfg['rl_offset_lamps'] * lamp_size_px(ch[:4])
            y = yy if np.isnan(y) else (1 - cfg['rl_line_alpha']) * y + cfg['rl_line_alpha'] * yy
        else:
            miss_l += 1
            if miss_l > hold:
                y, b = np.nan, None
        state[i], box[i], line[i] = s, b, y
    return state, box, line


RL_FEATURES = ['dur', 'red_frac', 'green_frac', 'h0', 'y0', 'x0', 'dy_all', 'sh_all', 'dx_all', 'big',
               'dy_red', 'sh_red', 'dx_red', 'away_red', 'dur_red', 'line_frac', 'rel0', 'rel1', 'lamp', 'rel_dy',
               # 배경 움직임을 뺀 실제 움직임 (단위: 차 크기, 차 크기/초)
               'sx', 'sy', 'ss', 'sxr', 'syr', 'path', 'vmed', 'vmax', 'vmin', 'asp0', 'asp1', 'h1', 'y1', 'xs0', 'xs1',
               'yel', 'unk', 'red_end', 'red_start', 'sx_r', 'sxa_r', 'sy_r', 'ss_r', 'aw_r', 'vmed_r', 'vmax_r', 'mov_r',
               'vx_r', 'vy_r', 'vs_r', 'red_late', 'rel_min', 'rel_max', 'lx', 'ly', 'ego_s', 'ego_t', 'ego_j',
               # 같은 시간대 다른 차들과 비교 (모두 같이 가면 신호를 잘못 본 것)
               'n_o', 'o_v', 'o_mov', 'o_away', 'v_rank']


def bg_inverse_steps(meta):
    """기준 프레임 i 의 '직전 기준 프레임 → i' 배경 변환의 역행렬 {i: 3×3}. 측정 실패는 빠짐(= 움직임 없음)"""
    out = {}
    for i, M in (meta.get('bg') or {}).items():
        if M is not None:
            A = np.eye(3)
            A[:2] = M
            out[i] = np.linalg.inv(A)
    return out


def bg_relative(f, inv, step):
    """프레임 f[k] 좌표 → f[0] 좌표 변환들. 구간 안에서만 곱함(영상 시작부터 누적하면 긴 영상에서 정밀도가 무너짐)"""
    want, cur, out = set(f.tolist()), np.eye(3), {f[0]: np.eye(3)}
    for i in range(f[0] + step, f[-1] + 1, step):
        if i in inv:
            cur = cur @ inv[i]
        if i in want:
            out[i] = cur
    return np.array([out[i] for i in f])


def _med3(x):
    return x if len(x) < 3 else np.r_[x[0], np.median(np.stack([x[:-2], x[1:-1], x[2:]]), 0), x[-1]]


def _motion_feats(g, rl, meta, inv):
    """배경 움직임을 뺀 궤적 특징. g 는 기준 프레임(5Hz)만. 반환: (특징, (중앙 속도, 앞으로 간 정도, 크기 변화))"""
    fps, W, H = meta['fps'], meta['W'], meta['H']
    state, box, line = rl['state'], rl['box'], rl['line']
    f = g.frame.to_numpy(int)
    R = bg_relative(f, inv, bg_step(fps))
    w, h = (g.x2 - g.x1).to_numpy(), (g.y2 - g.y1).to_numpy()
    xc, y2 = ((g.x1 + g.x2) / 2).to_numpy(), g.y2.to_numpy()
    q = np.einsum('nij,nj->ni', R, np.stack([xc, y2, np.ones(len(g))], 1))[:, :2]
    s = np.sqrt(np.abs(np.linalg.det(R[:, :2, :2])))
    ws, hs, x, y = _med3(w * s), _med3(h * s), _med3(q[:, 0]), _med3(q[:, 1])
    t, n0 = f / fps, 3                             # 5Hz 3개 = 0.6초
    st = np.array([state[i] for i in f])
    red, u = st == 'RED', np.median(np.sqrt(ws * hs))
    k = np.searchsorted(t, t - .6 - 1e-6, 'left')                 # 0.6초 전 대비 속도
    dt = np.maximum(t - t[k], 1e-3)
    ok = t - t[k] > .25
    vx, vy, vs = (x - x[k]) / u / dt, (y - y[k]) / u / dt, np.log(ws / ws[k]) / dt
    sp = np.hypot(vx, vy)
    v = sp[ok] if ok.any() else np.zeros(1)
    r = dict(sx=(x[-1] - x[0]) / u, sy=(y[0] - y[-1]) / u, ss=np.log(ws[-n0:].mean() / ws[:n0].mean()),
             sxr=np.ptp(x) / u, syr=np.ptp(y) / u, path=np.hypot(np.diff(x), np.diff(y)).sum() / u,
             vmed=np.median(v), vmax=np.percentile(v, 90), vmin=np.percentile(v, 10),
             asp0=np.median((w / h)[:n0]), asp1=np.median((w / h)[-n0:]), h1=h[-n0:].mean() / H, y1=y2[-n0:].mean() / H,
             xs0=xc[:n0].mean() / W - .5, xs1=xc[-n0:].mean() / W - .5, yel=np.mean(st == 'YELLOW'),
             unk=np.mean(st == 'UNKNOWN'), red_end=red[-n0:].mean(), red_start=red[:n0].mean(),
             **{c: 0. for c in ('sx_r', 'sxa_r', 'sy_r', 'ss_r', 'aw_r', 'vmed_r', 'vmax_r', 'mov_r', 'vx_r', 'vy_r', 'vs_r',
                                'red_late', 'rel_min', 'rel_max', 'lx', 'ly')})
    ri = np.flatnonzero(red)
    if len(ri) >= 2:
        a, b = ri[0], ri[-1]
        seg, oo = y[a:b + 1], ok & red
        r.update(sx_r=(x[b] - x[a]) / u, sxa_r=abs(x[b] - x[a]) / u, sy_r=(y[a] - y[b]) / u, ss_r=np.log(ws[b] / ws[a]),
                 aw_r=((np.maximum.accumulate(seg) - seg) / u).max(), red_late=t[a] - t[0])
        if oo.any():
            r.update(vmed_r=np.median(sp[oo]), vmax_r=np.percentile(sp[oo], 90), mov_r=np.mean(sp[oo] > .3),
                     vx_r=np.median(vx[oo]), vy_r=np.median(vy[oo]), vs_r=np.median(vs[oo]))
    rel = [(y2[j] - line[i]) / lamp_size_px(box[i][:4]) for j, i in enumerate(f) if box[i] is not None and not np.isnan(line[i])]
    if rel:
        r.update(rel_min=min(rel), rel_max=max(rel))
    lb = [box[i] for i in f if box[i] is not None]
    if lb:
        r.update(lx=np.median([(b[0] + b[2]) / 2 for b in lb]) / W - .5, ly=np.median([(b[1] + b[3]) / 2 for b in lb]) / H)
    ep = np.einsum('nij,j->ni', R, np.array([W / 2, H / 2, 1]))[:, :2]
    D = max(t[-1] - t[0], .2)
    r.update(ego_s=-np.log(s[-1]) / D, ego_t=np.hypot(*(ep[-1] - ep[0])) / W / D,
             ego_j=np.median(np.hypot(*np.diff(ep, axis=0).T)) / W * BG_HZ)
    return r, (r['vmed'], r['sy'], r['ss'])


def _window_feats(g, rl, meta):
    """궤적 한 구간의 움직임·신호 특징 (프레임 수·fps 와 무관한 비율·초 단위). 반환: (특징 dict, 대표 프레임)"""
    fps, W, H = meta['fps'], meta['W'], meta['H']
    state, box, line = rl['state'], rl['box'], rl['line']
    f = g.frame.to_numpy(int); y2 = g.y2.to_numpy(); h = (g.y2 - g.y1).to_numpy(); w = (g.x2 - g.x1).to_numpy()
    xc = ((g.x1 + g.x2) / 2).to_numpy()
    red = np.array([state[i] == 'RED' for i in f])
    hm, wm = np.median(h), np.median(w)
    n0 = 3                                         # 처음 0.6초 (5Hz 로 솎은 궤적)
    r = dict(dur=(f[-1] - f[0]) / fps, red_frac=red.mean(), green_frac=np.mean([state[i] == 'GREEN' for i in f]),
             h0=h[:n0].mean() / H, y0=y2[:n0].mean() / H, x0=abs(xc[:n0].mean() / W - .5),
             dy_all=(y2[0] - y2[-1]) / hm, sh_all=w[-1] / w[0], dx_all=(xc[-1] - xc[0]) / wm,
             big=float(g.cls.iloc[0] in (5, 7)), dy_red=0., sh_red=1., dx_red=0., away_red=0., dur_red=0.)
    ri = np.flatnonzero(red)
    peak = int(f[ri[len(ri) // 2]]) if len(ri) else int(f[len(f) // 2])
    if len(ri) >= 2:
        a, b = ri[0], ri[-1]
        away = (np.maximum.accumulate(y2[a:b + 1]) - y2[a:b + 1]) / hm     # 빨간불 동안 가장 멀리 간 정도
        r.update(dy_red=(y2[a] - y2[b]) / h[a], sh_red=w[b] / w[a], dx_red=(xc[b] - xc[a]) / w[a],
                 away_red=away.max(), dur_red=(f[b] - f[a]) / fps)
        if away.max() > 0:
            peak = int(f[a + int(np.argmax(away))])
    lv = [((y2[k] - line[i]) / lamp_size_px(box[i][:4]), lamp_size_px(box[i][:4]))
          for k, i in enumerate(f) if box[i] is not None and not np.isnan(line[i])]
    r.update(line_frac=len(lv) / len(f), rel0=lv[0][0] if lv else 0., rel1=lv[-1][0] if lv else 0.,
             lamp=np.median([v[1] for v in lv]) / H if lv else 0.)
    return r, peak


GEO_V, GEO_IN = ['ri', 'rc', 'rct', 'rs'], ['in', 'cw']   # 교차로 아래끝·횡단보도 아래/위끝·정지선 대비 차 바닥 위치, 교차로·횡단보도 안
GEO_FEATURES = ([f'{n}_{s}' for n in GEO_V for s in ('frac', '0', '1', 'min', 'max', 'r0', 'r1', 'xr')]
                + [f'{n}_{s}' for n in GEO_IN for s in ('m', '0', '1', 'rm', 'enter_r')])


def _geo_feats(g, rl, meta):
    """meta['geo'] = {프레임: (3, 2, 64) 교차로·횡단보도·정지선 마스크의 가로 64칸별 위·아래 끝 y/H} 로 본 차 바닥의 위치 특징"""
    geo, W, H = meta.get('geo') or {}, meta['W'], meta['H']
    ks, tol = np.array(sorted(geo)), 2 * bg_step(meta['fps'])
    f = g.frame.to_numpy(int); y2 = g.y2.to_numpy(); h = (g.y2 - g.y1).to_numpy()
    col = np.clip(((g.x1 + g.x2) / 2 / W * 64).to_numpy().astype(int), 0, 63)
    red = np.array([rl['state'][i] == 'RED' for i in f])
    V, IN = np.full((len(f), 4), np.nan), np.full((len(f), 2), np.nan)
    for k in range(len(f) if len(ks) else 0):
        n = ks[np.abs(ks - f[k]).argmin()]
        if abs(n - f[k]) > tol:
            continue
        P = geo[n].astype(float) * H
        s = P[2].mean(0)                           # 정지선: 그 칸이 비면 6칸 안의 가장 가까운 칸
        ok = np.flatnonzero(np.isfinite(s))
        sj = s[ok[np.abs(ok - col[k]).argmin()]] if len(ok) and np.abs(ok - col[k]).min() <= 6 else np.nan
        V[k] = np.clip((y2[k] - np.array([P[0, 1, col[k]], P[1, 1, col[k]], P[1, 0, col[k]], sj])) / h[k], -30, 30)
        IN[k] = [float(P[c, 0, col[k]] <= y2[k] <= P[c, 1, col[k]]) for c in (0, 1)]
    o = {}
    for nm, v in zip(GEO_V, V.T):
        ok = np.isfinite(v); vo, vr = v[ok], v[ok & red]
        o.update({nm + '_frac': ok.mean(), nm + '_0': vo[0] if len(vo) else 0, nm + '_1': vo[-1] if len(vo) else 0,
                  nm + '_min': vo.min() if len(vo) else 0, nm + '_max': vo.max() if len(vo) else 0,
                  nm + '_r0': vr[0] if len(vr) else 0, nm + '_r1': vr[-1] if len(vr) else 0,
                  nm + '_xr': float(len(vr) > 1 and vr[0] > 0 and vr.min() < 0)})   # 빨간불 동안 경계를 넘음
    for nm, v in zip(GEO_IN, IN.T):
        ok = np.isfinite(v); vo, vr = v[ok], v[ok & red]
        o.update({nm + '_m': vo.mean() if len(vo) else 0, nm + '_0': vo[0] if len(vo) else 0,
                  nm + '_1': vo[-1] if len(vo) else 0, nm + '_rm': vr.mean() if len(vr) else 0,
                  nm + '_enter_r': float(len(vr) > 1 and vr[0] == 0 and vr.max() == 1)})
    return o


def track_features(df, meta, rl, cfg=CFG):
    """차량 궤적별 신호위반 판정용 특징. 긴 궤적은 rl_win_sec 구간으로 나눠 구간마다 계산 (학습 클립 길이와 맞춤)"""
    fps, W, H = meta['fps'], meta['W'], meta['H']
    e = cfg['edge_px']                             # 화면 테두리에 닿은 박스(잘린 차)·아주 작은 박스(신호등·표지판 오인) 제외
    df = df[(df.x1 > e) & (df.y1 > e) & (df.x2 < W - e) & (df.y2 < H - e)
            & (df.y2 - df.y1 >= cfg['rl_min_h_ratio'] * H)].sort_values('frame')
    df = df[df.frame % bg_step(fps) == 0]          # 5Hz 로 솎음
    win, step = int(cfg['rl_win_sec'] * fps), max(1, int(cfg['rl_win_step_sec'] * fps))
    inv, rows, ctx = bg_inverse_steps(meta), [], []
    red3, phase = red_lamps(meta, cfg), red_phases(rl['state'], fps, cfg)
    for tid, g in df.groupby('id'):
        f0, f1 = int(g.frame.iloc[0]), int(g.frame.iloc[-1])
        starts = list(range(f0, max(f0, f1 - win) + 1, step))
        if f1 - win > starts[-1]:                  # 궤적 끝까지 덮는 마지막 구간
            starts.append(f1 - win)
        for s in starts:
            gg = g[(g.frame >= s) & (g.frame <= s + win)]
            if len(gg) < 3:
                continue
            r, peak = _window_feats(gg, rl, meta)
            r2, c = _motion_feats(gg, rl, meta, inv)
            fr = gg.frame.to_numpy(int)
            fr = fr[np.array([rl['state'][i] == 'RED' for i in fr], bool)]
            ph = np.bincount(phase[fr] + 1).argmax() - 1 if len(fr) else -1
            rows.append(dict(id=int(tid), frame=peak, start=s, end=s + win, cls=int(g.cls.iloc[0]), **r, **r2,
                             **_geo_feats(gg, rl, meta), red3=red3[fr].mean() if len(fr) else 0., phase=ph))
            ctx.append((gg.frame.iloc[0], gg.frame.iloc[-1], tid, r['dy_all'], *c))
    t = pd.DataFrame(rows)
    if len(t):   # 같은 시간대(실제 관측 프레임이 겹침) 다른 차들과 비교. 같은 차의 다른 구간은 제외
        K, add = np.array(ctx, float), []      # 열: 첫 프레임, 끝 프레임, id, dy_all, 중앙 속도, 앞으로 간 정도, 크기 변화
        for i in range(len(K)):
            o = (K[:, 0] < K[i, 1]) & (K[:, 1] > K[i, 0]) & (K[:, 2] != K[i, 2])
            m = o.sum()
            add.append(dict(rel_dy=K[i, 3] - np.median(K[o, 3]) if m else 0., n_o=m,
                            o_v=np.median(K[o, 4]) if m else 0., o_mov=np.mean(K[o, 4] > .3) if m else 0.,
                            o_away=np.mean((K[o, 5] > .3) & (K[o, 6] < -.1)) if m else 0.,
                            v_rank=np.mean(K[o, 4] < K[i, 4]) if m else .5))
        t = pd.concat([t, pd.DataFrame(add)], axis=1)
    return t


def red_lamps(meta, cfg=CFG):
    """프레임별 보이는 빨간 3구(이상) 신호등 수"""
    n, L = np.zeros(meta['n']), meta.get('lights', pd.DataFrame())
    if len(L):
        L = L[(L.conf >= cfg['light_conf']) & (L.state == 'RED') & (L.frame < meta['n'])]
        L = L[[light_aspect(b) >= cfg['rl_lamp_aspect'] for b in L[['x1', 'y1', 'x2', 'y2']].to_numpy()]]
        np.add.at(n, L.frame.to_numpy(int), 1)
    return n


def red_phases(state, fps, cfg=CFG):
    """프레임별 빨간불 구간 번호 (빨간불 아님 = -1). rl_phase_gap_sec 이하로 끊긴 빨간불은 같은 구간"""
    out, k, last = np.full(len(state), -1), -1, -10 ** 9
    for i, s in enumerate(state):
        if s == 'RED':
            if i - last > cfg['rl_phase_gap_sec'] * fps:
                k += 1
            out[i], last = k, i
    return out


def rl_decide(t, cfg=CFG, by=('phase',)):
    """행별 위반 여부. t: score·ok(빨간불 게이트)·red3·phase 열. 점수 ≥ rl_threshold, 또는
    빨간불 구간(by)에서 게이트 통과 차 중 1등이고 점수 ≥ rl_top_threshold 이며 빨간 3구가 보임"""
    s = t.score.where(t.ok, -1.0)
    top = s >= s.groupby([t[c] for c in by]).transform('max')
    return (t.ok & (t.score >= cfg['rl_threshold'])) | (t.ok & top & (t.phase >= 0) & (t.score >= cfg['rl_top_threshold'])
                                                       & (t.red3 >= cfg['rl_top_min_red3']))


def rl_score(X, model):
    """그래디언트 부스팅 트리(rl_model.json) 점수 0~1. 학습: train_rl_model.py"""
    X = np.asarray(X, np.float32)                  # sklearn 트리와 같은 정밀도로 비교
    raw = np.full(len(X), model["init"])
    for t in model['trees']:
        node = np.zeros(len(X), int)
        for _ in range(model['depth']):
            leaf = np.array(t['left'])[node] < 0
            go_left = X[np.arange(len(X)), np.maximum(np.array(t['feature'])[node], 0)] <= np.array(t['threshold'])[node]
            node = np.where(leaf, node, np.where(go_left, np.array(t['left'])[node], np.array(t['right'])[node]))
        raw += model['lr'] * np.array(t['value'])[node]
    return 1 / (1 + np.exp(-raw))


_MODEL = {}


def _model(path):
    if path not in _MODEL:
        _MODEL[path] = json.load(open(path))
    return _MODEL[path]


def red_light_events(df, meta, cfg=CFG):
    """빨간불 동안의 차량 움직임을 학습 모델로 채점 → 차량당 1건 (빨간불 조건을 통과한 구간 중 최고 점수).
    위반 = 점수 ≥ rl_threshold 이고 빨간불이 rl_min_red_sec 넘게 겹침. 반환: 차량별 채점 표(violation 열 포함), 프레임별 신호 정보"""
    fps = meta['fps']
    state, box, line = signal_timeline(meta.get('lights', pd.DataFrame()), meta, cfg)
    rl = dict(state=state, box=box, line=line)
    cols = ['id', 'frame', 'sec', 'cls', 'signal', 'line_y', 'score', 'violation', 'rule']
    t = track_features(df, meta, rl, cfg)
    if not len(t):
        return pd.DataFrame(columns=cols).astype({'violation': bool}), rl
    m = _model(cfg['rl_model'])
    t['score'] = rl_score(t[m['features']].fillna(0).to_numpy(float), m)
    t['ok'] = t.dur_red > cfg['rl_min_red_sec']    # 빨간불 조건을 먼저 보고, 통과한 구간 중 최고 점수
    t['violation'] = rl_decide(t, cfg)
    t = t.sort_values(['violation', 'ok', 'score'], ascending=False).drop_duplicates('id')
    ev = pd.DataFrame(dict(id=t.id, frame=t.frame, sec=(t.frame / fps).round(2), cls=t.cls,
                           signal=[state[i] for i in t.frame], line_y=[round(float(line[i]), 1) for i in t.frame],
                           score=t.score.round(3), violation=t.violation.astype(bool), rule='model'))
    return ev.sort_values('frame').reset_index(drop=True)[cols], rl


# ──────────────────────────────────────────────────────────────
# 오버레이 그리기 (클립·디버그 영상 공용)
# ──────────────────────────────────────────────────────────────
COL = dict(ON=(0, 200, 0), OFF=(0, 0, 255), WRONG_SIDE=(0, 140, 255), HAZARD=(255, 0, 255), UNKNOWN=(160, 160, 160))
LIGHT_COL = dict(RED=(0, 0, 255), YELLOW=(0, 215, 255), GREEN=(0, 200, 0), UNKNOWN=(180, 180, 180))
SIG_KO = dict(ON='ON', OFF='OFF', WRONG_SIDE='WRONG SIDE', HAZARD='HAZARD', UNKNOWN='UNKNOWN (too short)')


def _text(img, s, org, scale=0.6, col=(255, 255, 255), th=2):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def _plot(img, x0, y0, w, h, series, cur, title, ylim=None):
    """간단한 선 그래프 (series: [(x배열, y배열, 색)], cur: 현재 x)"""
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (30, 30, 30), -1)
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (200, 200, 200), 1)
    xs = np.concatenate([s[0] for s in series if len(s[0])]) if any(len(s[0]) for s in series) else np.array([0, 1])
    ys = np.concatenate([s[1] for s in series if len(s[1])]) if any(len(s[1]) for s in series) else np.array([0, 1])
    ys = ys[np.isfinite(ys)] if np.isfinite(ys).any() else np.array([0, 1])
    xa, xb = xs.min(), max(xs.max(), xs.min() + 1e-6)
    ya, yb = ylim if ylim else (ys.min(), max(ys.max(), ys.min() + 1e-6))
    for X, Y, c in series:
        ok = np.isfinite(Y)
        pts = np.stack([x0 + (X[ok] - xa) / (xb - xa) * w, y0 + h - (Y[ok] - ya) / (yb - ya) * h], 1)
        if len(pts) > 1:
            cv2.polylines(img, [np.clip(pts, [x0, y0], [x0 + w, y0 + h]).astype(np.int32)], False, c, 2)
    cx = int(x0 + (cur - xa) / (xb - xa) * w)
    cv2.line(img, (cx, y0), (cx, y0 + h), (255, 255, 255), 1)
    _text(img, title, (x0 + 5, y0 + 16), 0.45, (220, 220, 220), 1)


def draw_signal(img, i, rl):
    """기준 신호등(신호 색 박스) + 신호등 평행 라인 + 현재 신호"""
    st = rl['state'][i]
    col = LIGHT_COL[st]
    b = rl['box'][i]
    if b is not None:
        cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), col, 3)
    y = rl['line'][i]
    if np.isfinite(y):
        cv2.line(img, (0, int(y)), (img.shape[1], int(y)), (0, 0, 255) if st == 'RED' else (255, 255, 255), 2)
        _text(img, 'LIGHT LINE', (10, int(y) - 6), 0.5, (0, 0, 255) if st == 'RED' else (255, 255, 255), 1)
    _text(img, f'LIGHT {st}', (img.shape[1] - 230, img.shape[0] - 20), 0.8, col)


def draw_frame(img, i, meta, by_frame, lanes_ema, vx, ego, cfg, ev=None, trk=None, rl=None):
    """한 프레임에 디버그 정보 그리기. ev/trk 가 있으면 해당 이벤트 차량 강조 + 신호 그래프"""
    W, H, fps = meta['W'], meta['H'], meta['fps']
    raw = img.copy() if ev is not None else None          # 확대 창은 선을 그리기 전 원본에서 자름
    yt, yb = int(H * cfg['roi_top']), int(H * cfg['roi_bot'])
    roi = np.array([(int(W * .05), yb), (int(W * .45), yt), (int(W * .55), yt), (int(W * .98), yb)], np.int32)
    cv2.polylines(img, [roi], True, (0, 255, 255), 1)
    aL, bL, aR, bR = lanes_ema[i]
    for a, b, c in [(aL, bL, (255, 0, 0)), (aR, bR, (0, 0, 255))]:
        if np.isfinite(a):
            cv2.line(img, (int(a * yb + b), yb), (int(a * yt + b), yt), c, 3)
    v = int(vx[i])
    for y in range(0, H, 16):
        cv2.line(img, (v, y), (v, y + 8), (0, 255, 255), 1)
    rows = by_frame.get(i)
    if rows is not None:
        for r in rows.itertuples():
            if ev is not None and r.id == ev['id']:
                continue
            col = (180, 180, 180) if r.ok else (90, 90, 90)
            cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), col, 1)
            _text(img, f'id{r.id} d={r.d:+.1f}', (int(r.x1), max(14, int(r.y1) - 4)), 0.45, col, 1)
    _text(img, f'{i / fps:6.1f}s  f{i}', (10, 28), 0.8)
    if _in_ego(i, ego):
        _text(img, 'EGO LANE CHANGE (ignored)', (220, 28), 0.8, (0, 200, 255))
    if rl is not None:
        draw_signal(img, i, rl)
    if ev is None:
        return img

    col = COL[ev['signal']]
    t0, t1 = trk.index.min(), trk.index.max()
    if i in trk.index:
        r = trk.loc[i]
        x1, y1, x2, y2 = int(r.x1), int(r.y1), int(r.x2), int(r.y2)
        z = raw[max(0, y1):y2, max(0, x1):x2].copy()
        if z.size:
            am = amber_map(z) > 0.15                                  # 호박색 픽셀을 주황으로 칠해 보여줌
            img[max(0, y1):y2, max(0, x1):x2][am] = (0, 140, 255)
            s = 200 / max(z.shape[:2])                                # 확대 창 (원본, 주황 표시 없음)
            z = cv2.resize(z, None, fx=s, fy=s)
            cv2.rectangle(z, (0, 0), (z.shape[1] - 1, z.shape[0] - 1), col, 3)
            cv2.line(z, (z.shape[1] // 2, 0), (z.shape[1] // 2, z.shape[0]), col, 1)
            img[45:45 + z.shape[0], W - 10 - z.shape[1]:W - 10] = z
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 3)
        xm = (x1 + x2) // 2
        cv2.line(img, (xm, y1), (xm, y2), col, 1)
        _text(img, f'L {r.L * 1000:.0f}', (x1 + 2, y2 - 6), 0.5, (0, 200, 255), 1)
        _text(img, f'R {r.R * 1000:.0f}', (xm + 2, y2 - 6), 0.5, (0, 200, 255), 1)
        _text(img, f'id{ev["id"]} d={r.d:+.2f}', (x1, max(18, y1 - 30)), 0.6, col)
        _text(img, f'LANE CHANGE {"->R" if ev["dir"] == "R" else "L<-"} | SIGNAL {SIG_KO[ev["signal"]]}',
              (x1, max(38, y1 - 8)), 0.6, col)
    # 그래프: d, 호박색 L/R (클립 구간만)
    trk = trk.loc[ev['f0']:ev['f1']]
    fr = trk.index.to_numpy() / fps
    pw, ph, px = 380, 90, 10
    sa, sb = ev['frame'] - cfg['sig_pre_sec'] * fps, ev['frame'] + cfg['sig_post_sec'] * fps
    _plot(img, px, 45, pw, ph, [(fr, trk.d.to_numpy(), (0, 255, 255)), (fr, trk.ds.to_numpy(), (255, 255, 255))],
          i / fps, f'lateral d (car widths)  {ev["d_before"]:+.1f} -> {ev["d_after"]:+.1f}')
    _plot(img, px, 45 + ph + 8, pw, ph, [(fr, trk.L.to_numpy() * 1000, (255, 160, 0)),
                                         (fr, trk.R.to_numpy() * 1000, (0, 140, 255))],
          i / fps, f'amber L(blue) R(orange)  pulses={ev["pulses"]} '
                   + (f'period={ev["period"]}s' if np.isfinite(ev['period']) else 'no blink'))
    for xx in (sa, sb, ev['frame']):
        X = int(px + (xx / fps - fr.min()) / max(fr.max() - fr.min(), 1e-6) * pw)
        if px <= X <= px + pw:
            cv2.line(img, (X, 45), (X, 45 + 2 * ph + 8), (0, 255, 0) if xx != ev['frame'] else (0, 0, 255), 1)
    return img


# ──────────────────────────────────────────────────────────────
# 출력
# ──────────────────────────────────────────────────────────────
def find_ffmpeg():
    """정상 동작하는 ffmpeg (아나콘다의 고장 난 ffmpeg 회피: 환경변수 → Homebrew → PATH → pip imageio-ffmpeg 내장본)"""
    try:
        import imageio_ffmpeg
        bundled = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        bundled = None
    for c in [os.environ.get('FFMPEG'), '/opt/homebrew/bin/ffmpeg', '/usr/local/bin/ffmpeg', shutil.which('ffmpeg'), bundled]:
        if not c or not os.path.exists(c):
            continue
        try:
            subprocess.run([c, '-version'], capture_output=True, check=True, timeout=10)
            return c
        except Exception:
            continue
    raise RuntimeError('동작하는 ffmpeg 를 찾지 못함 (pip install imageio-ffmpeg 또는 brew install ffmpeg)')


def write_video(video, out_path, f0, f1, meta, draw):
    """f0~f1 프레임을 draw(img, i) 로 그려 H.264 mp4 로 저장"""
    tmp = out_path + '.tmp.mp4'
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), meta['fps'], (meta['W'], meta['H']))
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    for i in range(f0, f1 + 1):
        ok, img = cap.read()
        if not ok:
            break
        vw.write(draw(img, i))
    cap.release()
    vw.release()
    subprocess.run([find_ffmpeg(), '-y', '-loglevel', 'error', '-i', tmp, '-c:v', 'libx264', '-preset', 'veryfast',
                    '-crf', '23', '-pix_fmt', 'yuv420p', out_path], check=True)
    os.remove(tmp)
    return out_path


def export_event(video, k, e, d_all, t, ctx, out_dir, cfg=CFG):
    meta = ctx['meta']
    fps = meta['fps']
    trk = d_all[d_all.id == e['id']].drop_duplicates('frame').set_index('frame').sort_index()
    trk = trk.join(t[t.id == e['id']].drop_duplicates('frame').set_index('frame')[['ds']])
    f0 = max(0, int(e['frame'] - (cfg['sig_pre_sec'] + 0.5) * fps))
    f1 = min(meta['n'] - 1, int(e['frame'] + cfg['clip_post_sec'] * fps))
    tag = f'{k:02d}_id{e["id"]}_{e["sec"]:.1f}s_{e["dir"]}_{e["signal"]}'
    os.makedirs(out_dir, exist_ok=True)
    e = {**e.to_dict(), 'f0': f0, 'f1': f1}

    def draw(img, i):
        return draw_frame(img, i, meta, ctx['by_frame'], ctx['lanes_ema'], ctx['vx'], ctx['ego'], cfg, e, trk, ctx.get('rl'))
    if not cfg['overlay']:
        draw = lambda img, i: img                 # noqa: E731  표시 없이 원본
    clip = write_video(video, os.path.join(out_dir, tag + '.mp4'), f0, f1, meta, draw)
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(e['frame']))
    ok, img = cap.read()
    cap.release()
    photo = os.path.join(out_dir, tag + '.jpg')
    if ok:
        cv2.imwrite(photo, draw(img, int(e['frame'])))
    return photo, clip


def export_redlight(video, k, e, d_all, ctx, out_dir, cfg=CFG):
    """신호위반 클립: 위반 차량 빨간 박스 + 접지점 + 신호등·라인"""
    meta = ctx['meta']
    fps = meta['fps']
    trk = d_all[d_all.id == e['id']].drop_duplicates('frame').set_index('frame')
    f0 = max(0, int(e['frame'] - 3 * fps))
    f1 = min(meta['n'] - 1, int(e['frame'] + cfg['clip_post_sec'] * fps))
    tag = f'RL{k:02d}_id{e["id"]}_{e["sec"]:.1f}s_{e["signal"]}'
    os.makedirs(out_dir, exist_ok=True)

    def draw(img, i):
        img = draw_frame(img, i, meta, ctx['by_frame'], ctx['lanes_ema'], ctx['vx'], ctx['ego'], cfg, rl=ctx['rl'])
        if i in trk.index:
            r = trk.loc[i]
            x1, y1, x2, y2 = int(r.x1), int(r.y1), int(r.x2), int(r.y2)
            col = (0, 0, 255) if i >= e['frame'] else (0, 140, 255)
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 3)
            cv2.circle(img, ((x1 + x2) // 2, y2), 6, col, -1)
            _text(img, f'id{e["id"]} RED LIGHT VIOLATION' if i >= e['frame'] else f'id{e["id"]} approaching',
                  (x1, max(20, y1 - 8)), 0.6, col)
        if i >= e['frame']:
            _text(img, f'RED LIGHT VIOLATION  id{e["id"]}  {e["sec"]:.1f}s', (10, 60), 0.9, (0, 0, 255))
        return img
    if not cfg['overlay']:
        draw = lambda img, i: img                 # noqa: E731  표시 없이 원본
    clip = write_video(video, os.path.join(out_dir, tag + '.mp4'), f0, f1, meta, draw)
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(e['frame']))
    ok, img = cap.read()
    cap.release()
    photo = os.path.join(out_dir, tag + '.jpg')
    if ok:
        cv2.imwrite(photo, draw(img, int(e['frame'])))
    return photo, clip


# ──────────────────────────────────────────────────────────────
# 전체 실행
# ──────────────────────────────────────────────────────────────
def run(video, out_dir, cfg=CFG, progress=None, debug=False, log=None):
    """반환: (이벤트 표, [(사진, 클립), ...], 메타)"""
    log = log or (lambda msg: None)
    os.makedirs(out_dir, exist_ok=True)
    # 스캔(가장 느린 단계) 결과를 저장해 두고, 같은 영상이면 재사용 → 임계값 조정 시 몇 초 만에 재판정
    cache = os.path.join(out_dir, 'scan.pkl')
    key = (os.path.abspath(video), os.path.getsize(video), os.path.basename(cfg['yolo_weights']), cfg['conf'],
           cfg['imgsz'], cfg['roi_top'], cfg['roi_bot'], cfg['lane_alpha'], cfg['tracker'], str(cfg['tracker_args']), cfg['track_match_scale'],
           cfg['light_scan_conf'], cfg['light_conf'],
           os.path.getmtime(cfg['light_cnn']) if cfg['light_cnn'] and os.path.exists(cfg['light_cnn']) else 'hsv', 'bg1',
           os.path.getmtime(cfg['lane_seg']) if cfg['lane_seg'] and os.path.exists(cfg['lane_seg']) else 'noseg',
           *([os.path.getmtime(cfg['geo_seg'])] if cfg.get('geo_seg') and os.path.exists(cfg['geo_seg']) else []),
           *(['rider'] if cfg['rider_merge'] else []))
    hit = os.path.exists(cache) and pd.read_pickle(cache)
    if hit and hit[0] == key:
        log('1/3 이전 스캔 결과 재사용 (scan.pkl)')
        df, lanes_raw, lanes_ema, meta = hit[1]
    else:
        log('1/3 차량 추적·차선·깜빡이 신호 수집 중')
        df, lanes_raw, lanes_ema, meta = scan_video(video, out_dir, cfg, progress)
        pd.to_pickle((key, (df, lanes_raw, lanes_ema, meta)), cache)
    meta = dict(meta)
    vx = vanishing_x(lanes_raw, meta, cfg)
    d_all, t = add_lateral(df, vx, meta, cfg)
    ego = ego_lane_changes(lanes_raw, meta, cfg)
    log('2/3 차선 변경·깜빡이 판정 중')
    ev = find_events(t, meta, ego, cfg)
    x = lane_tracks(ev, d_all, t, meta)
    x['score'] = lane_scores(x, cfg).round(3) if len(x) else []
    sel = lane_events(ev, x, t, meta, cfg)
    res = judge(df, sel, meta, cfg) if len(sel) else pd.DataFrame()
    d_all.to_csv(os.path.join(out_dir, 'tracks.csv'), index=False)
    if len(x):
        x.to_csv(os.path.join(out_dir, 'candidates.csv'), index=False)    # 궤적별 후보 점수 (기준 미달 포함)
    rl_all, rl = red_light_events(df, meta, cfg)
    rl_all.to_csv(os.path.join(out_dir, 'red_light_scores.csv'), index=False)   # 차량별 신호위반 점수 (위반 아닌 차 포함)
    pd.DataFrame(dict(state=rl['state'], line_y=rl['line'])).rename_axis('frame').to_csv(
        os.path.join(out_dir, 'signal.csv'))                                      # 프레임별 신호·라인
    ctx = dict(meta=meta, by_frame={f: g for f, g in d_all.groupby('frame')}, lanes_ema=lanes_ema, vx=vx, ego=ego,
               rl=rl)
    viol = rl_all[rl_all.violation].reset_index(drop=True)
    log(f'3/3 클립 저장 중 (차선 변경 {len(res)}건, 신호위반 {len(viol)}건)')
    outs, paths = [], []
    for k, (_, e) in enumerate(res.iterrows(), 1):
        p, c = export_event(video, k, e, d_all, t, ctx, os.path.join(out_dir, 'clips' if cfg['overlay'] else 'clips_plain'), cfg)
        outs.append((p, c))
        paths.append(c)
    if len(res):
        res['clip'] = paths
        res = res.drop(columns=['seg', 'ego'])
    res.to_csv(os.path.join(out_dir, 'events.csv'), index=False)
    vpaths = []
    for k, (_, e) in enumerate(viol.iterrows(), 1):
        p, c = export_redlight(video, k, e, d_all, ctx, os.path.join(out_dir, 'clips' if cfg['overlay'] else 'clips_plain'), cfg)
        outs.append((p, c))
        vpaths.append(c)
    viol['clip'] = vpaths
    viol.to_csv(os.path.join(out_dir, 'red_light.csv'), index=False)
    meta['red_light'] = viol
    if debug:
        log('디버그 영상 저장 중 (전체 프레임)')
        meta['debug_video'] = write_video(
            video, os.path.join(out_dir, 'debug.mp4'), 0, meta['n'] - 1, meta,
            lambda img, i: draw_frame(img, i, meta, ctx['by_frame'], lanes_ema, vx, ego, cfg, rl=rl))
    meta['ego_changes'] = [round((a + b) / 2 / meta['fps'], 1) for a, b in ego]
    return res, outs, meta


# ──────────────────────────────────────────────────────────────
# GUI (Gradio)
# ──────────────────────────────────────────────────────────────
def launch_gui(out_root='outputs', share=False, cfg=CFG):
    import gradio as gr
    os.makedirs(out_root, exist_ok=True)

    def analyze(video, progress=gr.Progress()):
        if video is None:
            raise gr.Error('영상을 올려 주세요')
        out_dir = os.path.join(out_root, 'gui_runs', time.strftime('%Y%m%d_%H%M%S'))
        res, outs, meta = run(video, out_dir, cfg, progress=lambda p: progress(p, desc='분석 중'))
        n_off = int(res.signal.isin(['OFF', 'WRONG_SIDE']).sum()) if len(res) else 0
        n_unk = int((res.signal == 'UNKNOWN').sum()) if len(res) else 0
        summary = (f"영상 {meta['n'] / meta['fps']:.1f}초 | 차선 변경 {len(res)}건 | 깜빡이 미점등·오점등 {n_off}건"
                   + (f" | 관측 부족 판정불가 {n_unk}건" if n_unk else '') + f" | 신호위반 {len(meta['red_light'])}건")
        clips = [c for _, c in outs]
        table = res.drop(columns=['clip']) if len(res) else pd.DataFrame({'결과': ['차선 변경 없음']})
        return summary, [p for p, _ in outs], (clips[0] if clips else None), (clips or None), table

    with gr.Blocks(title='차선 변경·깜빡이·신호위반 판정') as demo:
        gr.Markdown('## 차선 변경 차량 탐지 · 깜빡이 점등 판정 · 신호위반')
        with gr.Row():
            inp = gr.Video(label='주행 영상')
            with gr.Column():
                btn = gr.Button('분석 시작', variant='primary')
                summary = gr.Textbox(label='요약')
        gallery = gr.Gallery(label='차선 변경 · 신호위반 장면', columns=3, height='auto')
        with gr.Row():
            clip_view = gr.Video(label='첫 번째 클립')
            clip_files = gr.File(label='클립 전체', file_count='multiple')
        table = gr.Dataframe(label='판정 내역')
        btn.click(analyze, inp, [summary, gallery, clip_view, clip_files, table])
    demo.launch(share=share, allowed_paths=[os.path.abspath(out_root)])


# ──────────────────────────────────────────────────────────────
# 명령줄
# ──────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description='차선 변경 차량 탐지 · 깜빡이 점등 판정 · 신호위반')
    ap.add_argument('--video', help='분석할 주행 영상')
    ap.add_argument('--out', default='outputs', help='결과 폴더')
    ap.add_argument('--debug', action='store_true', help='전체 프레임 디버그 영상(debug.mp4)도 저장')
    ap.add_argument('--gui', action='store_true', help='Gradio 웹 GUI')
    ap.add_argument('--share', action='store_true', help='GUI 외부 공유 링크')
    ap.add_argument('--roi-top', type=float, help=f"차선 탐색 영역 윗선 (기본 {CFG['roi_top']})")
    ap.add_argument('--roi-bot', type=float, help=f"차선 탐색 영역 아랫선 (기본 {CFG['roi_bot']})")
    args = ap.parse_args()
    cfg = dict(CFG)
    if args.roi_top is not None:
        cfg['roi_top'] = args.roi_top
    if args.roi_bot is not None:
        cfg['roi_bot'] = args.roi_bot
    if args.gui:
        return launch_gui(args.out, args.share, cfg)
    if not args.video:
        return ap.print_help()

    def bar(p):
        print(f'\r   진행 {p:5.0%}', end='', flush=True)
    res, outs, meta = run(args.video, args.out, cfg, progress=bar, debug=args.debug, log=lambda m: print('\n' + m))
    print(f"\n완료: {meta['n'] / meta['fps']:.1f}초 {meta['W']}x{meta['H']} {meta['fps']:.0f}fps"
          f" | 내 차 차로 변경(제외): {meta['ego_changes'] or '없음'}")
    if len(res):
        print(res[['id', 'sec', 'dir', 'shift', 'signal', 'pulses', 'period', 'clip']].to_string(index=False))
    else:
        print('차선 변경 없음')
    rlv = meta['red_light']
    print(f'신호위반 {len(rlv)}건' + (':\n' + rlv[['id', 'sec', 'signal', 'clip']].to_string(index=False) if len(rlv) else ''))
    if 'debug_video' in meta:
        print('디버그 영상:', meta['debug_video'])


if __name__ == '__main__':
    main()
