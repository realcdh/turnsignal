"""교차로·횡단보도·정지선 분할 U-Net 학습·예측 — 개발용(train_lane_seg.py 와 같은 틀). torch 필요

  .venv/bin/python train_geo_seg.py build                         # 프레임+라벨 → geo_data/X.npy, Y.npy(채널 3), meta.pkl
  .venv/bin/python train_geo_seg.py train --fold=0 [--minutes=58] # 겹 0~4 학습 → geo_data/unet_f0.pt
  .venv/bin/python train_geo_seg.py train --fold=-1               # 보류셋 뺀 전체로 학습 → unet_f-1.pt
  .venv/bin/python train_geo_seg.py predict --fold=0 [--all] [--every=2]
                                  # 그 겹 클립 예측 → geo_data/pred_f0.pkl. --all: 신호위반 전체(모든 겹+보류셋)+진로변경위반 클립 → pred_f0_all.pkl
  .venv/bin/python train_geo_seg.py merge                         # pred_f0~4, pred_f-1 → geo_oof.pkl
  .venv/bin/python train_geo_seg.py --check                       # 겹 나눔이 train_rl_model.py 와 같은지 (build 로 클립 목록을 읽어 느림)

- 클립 = 신호위반 클립(aihub/vs71555*/신호위반). 겹 = train_rl_model.py 신호위반 교차검증과 같은 5겹(같은 장면 묶음 단위), 보류셋(holdout_clips.json) = 겹 -1
- 라벨 채널 0 = '교차로' 폴리곤, 1 = '횡단보도' 폴리곤, 2 = '정지선' 폴리라인(굵기 5). 원본 해상도 → 640×360 은 (640/W, 360/H) 로 변환
- build: 보류셋 아닌 클립에서 라벨 있는 프레임을 클립당 최대 15장(균등 간격)
- 손실 = 채널별 BCE+Dice 평균, 검증 IoU 는 채널별 출력
- 예측 = {클립: {AI Hub 프레임 번호: float16 (3, 2, 64)}}. 채널마다 확률>0.5 마스크(면적 100px 미만 제거)를 가로 64칸(10px 폭)으로 나눠
  칸마다 마스크 최상단·최하단 y / 360 (0~1, 없으면 nan)
- 옵션: --dir=geo_data  --bs=16 --chunk=1500 --lr=0.002 (train)
"""
import glob
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import train_rl_model as R
import turnsignal_app as tp

W, H = tp.SEG_W, tp.SEG_H
HOLD = os.path.join(tp.HERE, 'holdout_clips.json')
SCANS = ['full_straight', 'full_left', 'full_lane_all', 'full_new']      # train_rl_model.py 신호위반 교차검증 입력
DEV = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
D = os.path.join(tp.HERE, R.opt('dir') or 'geo_data')
NAMES = ('교차로', '횡단보도', '정지선')
MIN_AREA = 100      # 640×360 기준 픽셀
PER_CLIP = 10


def dirs_of(kind, root='vs71555*'):
    return {R.nf(os.path.basename(p)): p for p in glob.glob(f'{tp.HERE}/aihub/{root}/{kind}/*/*') if os.path.isdir(p)}


def fold_map():
    """train_rl_model.py main 과 같은 계산: 클립 이름(스캔 폴더 + 스캔 실패 클립, 보류셋 뺌) → 겹 번호. 보류셋은 -1 (NFC 이름)"""
    names = {os.path.basename(os.path.dirname(p)) for d in SCANS for p in glob.glob(f'{tp.HERE}/{d}/runs/*/scan.pkl')}
    for d in SCANS:
        for f in glob.glob(f'{tp.HERE}/{d}/summary*.csv'):
            s = pd.read_csv(f)
            if 'failed' in s:
                names |= set(s[s.failed == True]['clip'])
    hold = set(json.load(open(HOLD)))
    grp = R.scene_groups(sorted(names | hold))
    f = R.clip_folds(sorted(names - hold), grp)
    out = {R.nf(c): v for c, v in f.items()}
    out.update({R.nf(c): -1 for c in hold})
    return out


def folds():
    """신호위반 클립(프레임 폴더가 있는 것) → 겹 번호"""
    fm, fr = fold_map(), dirs_of('신호위반')
    return {c: fm[c] for c in fr if c in fm}


def frame_num(path):
    return int(os.path.basename(path).rsplit('_', 1)[1].split('.')[0])


def shapes_of(lab):
    """라벨 폴더 → {프레임 번호: [(채널, 폴리곤/폴리라인 (원본 좌표))]}"""
    out = {}
    for f in glob.glob(os.path.join(lab, '*.json')):
        L = []
        for x in json.load(open(f))['Annotation']['annotations']:
            n = R.nf(x['Object Name'])
            ch = next((i for i, s in enumerate(NAMES) if n.startswith(s)), None)
            for pl in (x.get('Polygon') or x.get('Polyline') or []) if ch is not None else []:
                p = np.array(pl, float).reshape(-1, 2)
                if len(p) >= 2:
                    L.append((ch, p))
        out[frame_num(f)] = L
    return out


def draw(L, wh):
    """도형 → (3, H, W) uint8 마스크 (0/255). wh = 원본 (너비, 높이)"""
    m = np.zeros((3, H, W), np.uint8)
    for ch, p in L:
        q = np.round(p * [W / wh[0], H / wh[1]]).astype(np.int32).reshape(-1, 1, 2)
        if ch == 2:
            cv2.polylines(m[ch], [q], False, 255, 5)
        elif len(q) >= 3:
            cv2.fillPoly(m[ch], [q], 255)
    return m


def job(a):
    clip, fd, ld = a
    L = shapes_of(ld)
    jpg = {frame_num(p): p for p in glob.glob(os.path.join(fd, '*.jpg'))}
    ks = [k for k in sorted(L) if k in jpg]
    out = []
    for k in [ks[i] for i in np.unique(np.linspace(0, len(ks) - 1, min(PER_CLIP, len(ks))).round().astype(int))] if ks else []:
        im = cv2.imread(jpg[k])
        if im is not None:
            out.append((clip, k, cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1], draw(L[k], im.shape[1::-1])))
    return out


def build():
    F_ = folds()
    fr, lb = dirs_of('신호위반'), dirs_of('신호위반', 'l71555')
    jobs = [(c, fr[c], lb[c]) for c in sorted(F_) if F_[c] != -1 and c in lb]
    os.makedirs(D, exist_ok=True)
    rows = []
    with Pool(12) as p:
        for i, r in enumerate(p.imap(job, jobs, chunksize=4)):
            rows.append(r)
            if i % 100 == 0:
                print(i, '/', len(jobs), flush=True)
    n = sum(len(r) for r in rows)
    X = np.lib.format.open_memmap(f'{D}/X.npy', 'w+', np.uint8, (n, H, W, 3))
    Y = np.lib.format.open_memmap(f'{D}/Y.npy', 'w+', np.uint8, (n, 3, H, W))
    meta, i = [], 0
    for r in rows:
        for clip, k, im, m in r:
            X[i], Y[i] = im, m
            meta.append((clip, k, F_[clip]))
            i += 1
    X.flush()
    Y.flush()
    pickle.dump(meta, open(f'{D}/meta.pkl', 'wb'))
    has = (Y.reshape(n, 3, -1).max(2) > 0).mean(0)
    print('done', n, '프레임', f'({X.nbytes / 1e9 + Y.nbytes / 1e9:.1f}GB)', '| 라벨 있는 프레임 비율', dict(zip(NAMES, has.round(3))))


class DS(Dataset):
    def __init__(s, idx, aug):
        s.idx, s.aug, s.X, s.Y = np.asarray(idx), aug, None, None

    def __len__(s):
        return len(s.idx)

    def __getitem__(s, i):
        if s.X is None:
            s.X, s.Y = np.load(f'{D}/X.npy', mmap_mode='r'), np.load(f'{D}/Y.npy', mmap_mode='r')
        x, y = np.array(s.X[s.idx[i]]), np.array(s.Y[s.idx[i]])
        if s.aug and np.random.rand() < 0.5:
            x, y = x[:, ::-1], y[:, :, ::-1]
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))


def pad16(x):
    """높이·너비를 16의 배수로 (아래·오른쪽 복제 패딩)"""
    ph, pw = (-x.shape[-2]) % 16, (-x.shape[-1]) % 16
    return F.pad(x, (0, pw, 0, ph), mode='replicate') if ph or pw else x


def aug_gpu(x, y):
    """x uint8 B,H,W,3 / y B,3,H,W → 무작위 배율(0.85~1.2)·320×512 자르기·밝기·대비"""
    x, y = x.permute(0, 3, 1, 2).float() / 255, (y > 0).float()
    s = float(np.random.uniform(0.85, 1.2))
    if abs(s - 1) > 0.02:
        x = F.interpolate(x, scale_factor=s, mode='bilinear', align_corners=False)
        y = F.interpolate(y, scale_factor=s, mode='bilinear', align_corners=False)
    ch, cw = 320, 512
    ph, pw = max(0, ch - x.shape[-2]), max(0, cw - x.shape[-1])
    if ph or pw:
        x, y = F.pad(x, (0, pw, 0, ph)), F.pad(y, (0, pw, 0, ph))
    oy, ox = np.random.randint(0, x.shape[-2] - ch + 1), np.random.randint(0, x.shape[-1] - cw + 1)
    x, y = x[:, :, oy:oy + ch, ox:ox + cw], y[:, :, oy:oy + ch, ox:ox + cw]
    B = x.shape[0]
    br, ct = (torch.empty(B, 1, 1, 1, device=x.device).uniform_(a, b) for a, b in ((0.6, 1.4), (0.7, 1.3)))
    m = x.mean((1, 2, 3), keepdim=True)
    return (((x - m) * ct + m) * br).clamp(0, 1), (y > 0.5).float()


def loss_fn(lo, y):
    """채널별 BCE+Dice 의 평균 (정지선은 가늘어서 양성 가중 4)"""
    pw = torch.tensor([1., 1., 4.], device=lo.device).view(1, 3, 1, 1)
    bce = F.binary_cross_entropy_with_logits(lo, y, pos_weight=pw, reduction='none').mean((0, 2, 3))
    p = torch.sigmoid(lo)
    d = 1 - (2 * (p * y).sum((2, 3)) + 1) / (p.sum((2, 3)) + y.sum((2, 3)) + 1)
    return (bce + d.mean(0)).mean()


def train(fold, minutes, bs, chunk, lr0):
    meta = pickle.load(open(f'{D}/meta.pkl', 'rb'))
    fo = np.array([m[2] for m in meta])
    tr, va = np.where((fo != fold) & (fo != -1))[0], np.where(fo == fold)[0][::6]
    print('train', len(tr), 'val', len(va), flush=True)
    net = tp.solid_net(3).to(DEV).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=lr0, weight_decay=1e-4)
    dl_va = DataLoader(DS(va, False), batch_size=8, num_workers=2)

    def validate():
        net.eval()
        I, U = np.zeros(3), np.zeros(3)
        with torch.no_grad():
            for x, y in dl_va:
                p = (net(pad16(x.permute(0, 3, 1, 2).float().div(255).to(DEV)))[:, :, :H, :W] > 0).cpu()
                g = y > 0
                I, U = I + (p & g).sum((0, 2, 3)).numpy(), U + (p | g).sum((0, 2, 3)).numpy()
        net.train()
        return I / np.maximum(U, 1)

    budget, t0, seen, ep, done = minutes * 60, time.time(), 0, 0, False
    net.train()
    while not done:
        ep += 1
        dl = DataLoader(DS(np.random.choice(tr, min(chunk, len(tr)), replace=False), True), batch_size=bs, shuffle=True, num_workers=4, drop_last=True)
        tl = n = 0
        for x, y in dl:
            fr = (time.time() - t0) / budget
            if fr >= 1:
                done = True
                break
            lr = lr0 * min(1, (seen + 1) / 300) * (0.5 * (1 + np.cos(np.pi * fr)) * 0.98 + 0.02)   # 워밍업 300장 + 코사인
            for g in opt.param_groups:
                g['lr'] = lr
            x, y = aug_gpu(x.to(DEV), y.to(DEV))
            loss = loss_fn(net(x.contiguous(memory_format=torch.channels_last)), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl, n, seen = tl + loss.item(), n + 1, seen + len(x)
        iou = validate()
        print(f'ep {ep} {seen / (time.time() - t0):.1f}img/s t={(time.time() - t0) / 60:.1f}m imgs={seen} lr={lr:.5f} loss={tl / max(n, 1):.4f} '
              + ' '.join(f'IoU{c}={v:.4f}' for c, v in zip(NAMES, iou)), flush=True)
    out = f'{D}/unet_f{fold}.pt'
    torch.save(net.state_dict(), out)
    print('saved', out, f'{(time.time() - t0) / 60:.1f}분')


mask_cols = tp.mask_cols


class FrameDS(Dataset):
    def __init__(s, items):
        s.items = items

    def __len__(s):
        return len(s.items)

    def __getitem__(s, i):
        im = cv2.resize(cv2.imread(s.items[i][2]), (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        return torch.from_numpy(np.ascontiguousarray(im)), i


def predict(fold, every=1, all_=False):
    F_, fr = folds(), dirs_of('신호위반')
    clips = sorted(F_ if all_ else (c for c, f in F_.items() if f == fold))
    if all_:
        fr = {**fr, **dirs_of('진로변경위반', 'vs71555')}
        clips += sorted(c for c in fr if c not in F_)
    items = []
    for c in clips:
        ps = sorted(glob.glob(fr[c] + '/*.jpg'), key=frame_num)
        items += [(c, frame_num(p), p) for p in ps[::every]]
    print(len(clips), '클립', len(items), '프레임', flush=True)
    net = tp.solid_net(3).to(DEV)
    net.load_state_dict(torch.load(f'{D}/unet_f{fold}.pt', map_location=DEV))
    net.eval()
    pred, t0 = {c: {} for c in clips}, time.time()
    with torch.no_grad():
        for x, idx in DataLoader(FrameDS(items), batch_size=16, num_workers=6):
            p = torch.sigmoid(net(pad16(x.permute(0, 3, 1, 2).float().div(255).to(DEV))))[:, :, :H, :W].cpu().numpy()
            for pi, i in zip(p, idx.tolist()):
                pred[items[i][0]][items[i][1]] = mask_cols(pi)
    pickle.dump(pred, open(f'{D}/pred_f{fold}{"_all" if all_ else ""}.pkl', 'wb'))
    print(f'예측 {len(items)}장 {time.time() - t0:.0f}초')


def merge():
    out = {}
    for f in (0, 1, 2, 3, 4, -1):
        out.update(pickle.load(open(f'{D}/pred_f{f}.pkl', 'rb')))
    pickle.dump(out, open(os.path.join(tp.HERE, 'geo_oof.pkl'), 'wb'))
    print('geo_oof.pkl', len(out), '클립')


def check():
    """train_rl_model.py main 과 똑같이 build 로 클립 목록을 읽고 겹을 계산해 내 겹과 비교"""
    _, clips = R.build(SCANS)
    hold = set(json.load(open(HOLD)))
    ch = clips[~clips['clip'].isin(hold)]
    ref = R.clip_folds(ch['clip'], R.scene_groups(sorted(set(clips['clip']) | hold)))
    ref = {R.nf(c): v for c, v in ref.items()}
    ref.update({R.nf(c): -1 for c in hold})
    mine = fold_map()
    sig = {c: v for c, v in ref.items() if '진로변경' not in c}
    fm = folds()
    print('겹 일치(전체)', sum(mine.get(c) == v for c, v in ref.items()), '/', len(ref))
    print('겹 일치(신호위반 클립)', sum(fm.get(c) == v for c, v in sig.items()), '/', len(sig), '| 프레임 폴더 있는 신호위반 클립', len(fm))
    print('겹별 클립 수', {f: sum(v == f for v in fm.values()) for f in (-1, 0, 1, 2, 3, 4)})


if __name__ == '__main__':
    cmd = next((x for x in sys.argv[1:] if not x.startswith('--')), '')
    fold = int(R.opt('fold') or 0)
    if '--check' in sys.argv:
        check()
    elif cmd == 'build':
        build()
    elif cmd == 'train':
        train(fold, float(R.opt('minutes') or 58), int(R.opt('bs') or 16), int(R.opt('chunk') or 1500), float(R.opt('lr') or 2e-3))
    elif cmd == 'predict':
        predict(fold, int(R.opt('every') or 1), '--all' in sys.argv)
    elif cmd == 'merge':
        merge()
    else:
        print(__doc__)
