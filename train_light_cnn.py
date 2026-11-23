"""신호등 색 CNN(light_cnn.pt) 학습 — 개발용. scikit-learn 필요(교차검증 나눔), 프로그램 실행에는 불필요

  .venv/bin/python train_light_cnn.py full_straight full_left full_lane_all

1) 우리 탐지기가 잡은 신호등 박스를 AI Hub 신호등 라벨(적색·황색·녹색 점등)과 짝지어 이미지 조각 수집 → light_crops.npz
   - 라벨 박스와 겹치지 않는 탐지 박스(신호위반 클립), '터널 등' 라벨과 겹치는 박스 = UNKNOWN(신호 아님)
   - 좌회전 화살표만 라벨된 박스는 직진 기준 색을 알 수 없어 제외
2) train_rl_model 과 같은 5겹(같은 사건 묶음 단위)으로 학습 → 겹 밖 정확도 출력,
   각 클립의 신호등 색을 '그 클립을 안 본 모델'로 다시 판정 → light_states_oof.pkl (신호위반 판정 교차검증용)
3) 전체로 학습 → light_cnn.pt
"""
import glob
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch

import eval_71555 as E
import train_rl_model as R
import turnsignal_app as tp

CLS = tp.LIGHT_CLASSES
GTMAP = {'적색': 'RED', '황색': 'YELLOW', '녹색': 'GREEN', '좌회전': None, '터널 등': 'UNKNOWN'}
CAP = dict(RED=30, YELLOW=60, GREEN=60, UNKNOWN=30)      # 클립당 최대 조각 수 (빨강이 압도적으로 많음)
DEV = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'


def gt_lights(lab_dir):
    out = {}
    for f in glob.glob(os.path.join(lab_dir, '*.json')):
        k = int(os.path.basename(f).rsplit('_', 1)[1].split('.')[0])
        L = []
        for x in json.load(open(f))['Annotation']['annotations']:
            n = R.nf(x['Object Name'])
            if 'Bbox Cordinate' in x:
                L += [(x['Bbox Cordinate'], c) for key, c in GTMAP.items() if n.startswith(key)]
        if L:
            out[k] = L
    return out


def overlap(d, g):
    ix = max(0, min(d[2], g[2]) - max(d[0], g[0]))
    iy = max(0, min(d[3], g[3]) - max(d[1], g[1]))
    return ix * iy / max(1, (d[2] - d[0]) * (d[3] - d[1]))


def scans(dirs):
    for d in dirs:
        for pkl in sorted(glob.glob(f'{d}/runs/*/scan.pkl')):
            yield os.path.basename(os.path.dirname(pkl)), pkl


def collect(dirs, rng):
    X, y, clip, is_det = [], [], [], []
    for c, pkl in scans(dirs):
        neg = '진로변경' in c
        lab = glob.glob(f'aihub/l71555/{"진로변경위반" if neg else "신호위반"}/*/{c}')[0]
        gt = gt_lights(lab)
        if not gt:
            continue
        _, (_, _, _, meta) = pd.read_pickle(pkl)
        lights = meta['lights'][meta['lights'].conf >= 0.03]
        frames = sorted(glob.glob(R.FRAMES[c] + '/*.jpg'))
        idx = E.frame_index(R.FRAMES[c])
        got = {k: [] for k in CLS}
        for k, L in gt.items():
            if k not in idx:
                continue
            img = cv2.imread(frames[idx[k]])
            for r in lights[lights.frame == idx[k]].itertuples():
                d = (r.x1, r.y1, r.x2, r.y2)
                ov = max(((overlap(d, b), c_) for b, c_ in L), key=lambda t: t[0])
                if ov[0] >= 0.5 and ov[1]:
                    got[ov[1]].append((img, d, 1))
                elif ov[0] == 0 and not neg:          # 라벨된 신호등과 전혀 안 겹침 = 신호 아님
                    got['UNKNOWN'].append((img, d, 1))
            for b, c_ in L:                           # 라벨 박스 자체도 조각으로 (자료 보강)
                if c_:
                    got[c_].append((img, b, 0))
        for k, items in got.items():
            for j in rng.permutation(len(items))[:CAP[k]]:
                img, b, det = items[j]
                X.append(tp.light_crop(img, b)); y.append(CLS.index(k)); clip.append(c); is_det.append(det)
    return np.array(X), np.array(y), np.array(clip), np.array(is_det, bool)


def train(X, y, epochs=6, seed=0):
    torch.manual_seed(seed)
    net = tp.light_net().to(DEV)
    w = torch.tensor((len(y) / (np.bincount(y, minlength=len(CLS)) + 1)) ** 0.5, dtype=torch.float32, device=DEV)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * (len(y) // 256 + 1))
    lossf = torch.nn.CrossEntropyLoss(weight=w / w.mean())
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        net.train()
        perm = rng.permutation(len(y))
        for s in range(0, len(y), 256):
            b = perm[s:s + 256]
            xb = torch.from_numpy(X[b]).to(DEV).permute(0, 3, 1, 2).float() / 255
            gain = torch.empty(len(b), 1, 1, 1, device=DEV).uniform_(0.6, 1.4)          # 밝기·대비 흔들기
            bias = torch.empty(len(b), 1, 1, 1, device=DEV).uniform_(-0.12, 0.12)
            xb = (xb * gain + bias).clamp(0, 1)
            dx, dy = rng.integers(-3, 4, 2)
            xb = torch.roll(xb, (int(dy), int(dx)), (2, 3))                                # 위치 살짝 밀기
            loss = lossf(net(xb), torch.from_numpy(y[b]).to(DEV))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net.cpu().eval()


def predict(net, X):
    out = []
    with torch.no_grad():
        for s in range(0, len(X), 1024):
            out.append(net(torch.from_numpy(X[s:s + 1024]).permute(0, 3, 1, 2).float() / 255).argmax(1).numpy())
    return np.concatenate(out) if out else np.array([], int)


def relabel(dirs, nets, fold):
    """클립마다 그 클립을 안 본 모델로 신호등 행 전체(판정 점수 이상) 색 판정"""
    states = {}
    for c, pkl in scans(dirs):
        _, (_, _, _, meta) = pd.read_pickle(pkl)
        L = meta['lights']
        st = np.array(['UNKNOWN'] * len(L), object)
        use = np.flatnonzero(L.conf.to_numpy() >= tp.CFG['light_conf'])
        if len(use):
            frames = sorted(glob.glob(R.FRAMES[c] + '/*.jpg'))
            fr = L.frame.to_numpy()
            crops, cache = [], {}
            for j in use:
                if fr[j] not in cache:
                    cache = {fr[j]: cv2.imread(frames[min(fr[j], len(frames) - 1)])}
                r = L.iloc[j]
                crops.append(tp.light_crop(cache[fr[j]], (r.x1, r.y1, r.x2, r.y2)))
            st[use] = [CLS[i] for i in predict(nets[fold[c]], np.array(crops))]
        states[c] = st
    return states


def report(name, yt, yp):
    cm = pd.crosstab(pd.Series([CLS[i] for i in yt], name='정답'), pd.Series([CLS[i] for i in yp], name='판정'))
    print(f'{name}: 정확도 {np.mean(yt == yp):.1%} (n={len(yt)})\n{cm}')


if __name__ == '__main__':
    dirs = sys.argv[1:]
    rng = np.random.default_rng(0)
    if os.path.exists('light_crops.npz'):
        z = np.load('light_crops.npz'); X, y, clip, det = z['X'], z['y'], z['clip'], z['det']
    else:
        X, y, clip, det = collect(dirs, rng)
        np.savez('light_crops.npz', X=X, y=y, clip=clip, det=det)
    print('조각', len(y), dict(zip(CLS, np.bincount(y, minlength=len(CLS)))))
    names = sorted({c for c, _ in scans(dirs)})
    fold = R.clip_folds(names, R.scene_groups(names))
    f_of = np.array([fold[c] for c in clip])
    nets, yt, yp = {}, [], []
    for f in range(5):
        nets[f] = train(X[f_of != f], y[f_of != f])
        te = (f_of == f) & det                       # 시험은 탐지 박스 조각만 (실제 판정과 같은 조건)
        yt.append(y[te]); yp.append(predict(nets[f], X[te]))
        print(f'겹 {f}: {np.mean(yt[-1] == yp[-1]):.1%}', flush=True)
    report('CNN 교차검증 (탐지 박스)', np.concatenate(yt), np.concatenate(yp))
    pd.to_pickle(relabel(dirs, nets, fold), 'light_states_oof.pkl')
    full = train(X, y)
    torch.save(full.state_dict(), os.path.join(tp.HERE, 'light_cnn.pt'))
    print('저장: light_cnn.pt, light_states_oof.pkl')
