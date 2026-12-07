"""흰 실선 분할 U-Net(lane_seg.pt) 학습·예측 — 개발용. torch 필요

  .venv/bin/python train_lane_seg.py build                    # 프레임+라벨 → seg_data/X.npy, Y.npy, meta.pkl
  .venv/bin/python train_lane_seg.py train --fold=0 [--minutes=58]   # 겹 0~4 학습 → seg_data/unet_f0.pt
  .venv/bin/python train_lane_seg.py train --fold=-1          # 보류셋 뺀 전체로 학습 → unet_f-1.pt, lane_seg.pt
  .venv/bin/python train_lane_seg.py predict --fold=0         # 그 겹 클립 예측 → seg_data/pred_f0.pkl (fold=-1 은 보류셋)
  .venv/bin/python train_lane_seg.py merge                    # pred_f0~4 → lane_solid_oof.pkl (train_lane_model.py --solid 입력)

- 클립 = 진로변경위반 클립. 보류셋(holdout_clips.json) = 겹 -1, 나머지는 train_lane_model.py 와 같은 5겹(같은 장면 묶음 단위)
- 라벨 = '백색 실선' 폴리라인을 640×360 마스크에 굵기 3으로 그림. 라벨 있는 프레임을 2장에 1장씩 씀
- 예측 = {클립: {AI Hub 프레임 번호: [Nx2 폴리라인, 1280×720 기준 좌표]}}. 교차검증용이므로 겹 밖 모델로 그 겹을 예측함
- 옵션: --dir=seg_data  --bs=16 --chunk=1500 --lr=0.002 (train)  --check (겹 나눔만 만들어 lane_folds.json 과 비교)
"""
import glob
import json
import os
import pickle
import shutil
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import train_rl_model as R
import turnsignal_app as tp

W, H = tp.SEG_W, tp.SEG_H
HOLD = os.path.join(tp.HERE, 'holdout_clips.json')
DEV = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
D = os.path.join(tp.HERE, R.opt('dir') or 'seg_data')
MIN_AREA = 150      # 640×360 기준 픽셀


def clip_dirs():
    """NFC 클립 이름 → (프레임 폴더, 라벨 폴더)"""
    fr = {R.nf(os.path.basename(p)): p for p in glob.glob(f'{tp.HERE}/aihub/vs71555/진로변경위반/*/*') if os.path.isdir(p)}
    lb = {R.nf(os.path.basename(p)): p for p in glob.glob(f'{tp.HERE}/aihub/l71555/진로변경위반/*/*') if os.path.isdir(p)}
    return fr, lb


def folds():
    """클립 → 겹 번호 (보류셋 -1)"""
    fr, _ = clip_dirs()
    hold = {R.nf(c) for c in json.load(open(HOLD))}
    f = R.clip_folds([c for c in fr if c not in hold], R.scene_groups(sorted(json.load(open(R.GROUPS)))))
    return {c: f.get(c, -1) for c in fr}


def lines_of(lab):
    """라벨 폴더 → {프레임 번호: [백색 실선 폴리라인 (원본 좌표)]}"""
    out = {}
    for f in glob.glob(os.path.join(lab, '*.json')):
        k = int(os.path.basename(f).rsplit('_', 1)[1].split('.')[0])
        L = []
        for x in json.load(open(f))['Annotation']['annotations']:
            if R.nf(x['Object Name']).startswith('백색 실선') and x.get('Polyline'):
                for pl in x['Polyline']:
                    p = np.array(pl, float).reshape(-1, 2)
                    if len(p) >= 2:
                        L.append(p)
        out[k] = L
    return out


def frame_num(path):
    return int(os.path.basename(path).rsplit('_', 1)[1].split('.')[0])


def job(a):
    clip, fd, ld = a
    L = lines_of(ld)
    out = []
    for k in sorted(L)[::2]:
        fs = glob.glob(os.path.join(fd, f'*_{k:03d}.jpg'))
        im = cv2.imread(fs[0]) if fs else None
        if im is None:
            continue
        m = np.zeros((H, W), np.uint8)
        for p in L[k]:
            # ponytail: 원본 해상도와 무관하게 p / 2 (1280×720 가정). 그 외 해상도 클립은 라벨이 어긋남.
            #           (640/W, 360/H) 로 곱하면 고쳐지나 재학습 필요
            cv2.polylines(m, [np.round(p / 2).astype(np.int32).reshape(-1, 1, 2)], False, 255, 3)
        out.append((clip, k, cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1], m))
    return out


def build():
    F_ = folds()
    fr, lb = clip_dirs()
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
    Y = np.lib.format.open_memmap(f'{D}/Y.npy', 'w+', np.uint8, (n, H, W))
    meta, i = [], 0
    for r in rows:
        for clip, k, im, m in r:
            X[i], Y[i] = im, m
            meta.append((clip, k, F_[clip]))
            i += 1
    X.flush()
    Y.flush()
    pickle.dump(meta, open(f'{D}/meta.pkl', 'wb'))
    print('done', n, '프레임, 선 픽셀 비율', float((Y[::20] > 0).mean()))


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
            x, y = x[:, ::-1], y[:, ::-1]
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))


def pad16(x):
    """높이·너비를 16의 배수로 (아래·오른쪽 복제 패딩)"""
    ph, pw = (-x.shape[-2]) % 16, (-x.shape[-1]) % 16
    return F.pad(x, (0, pw, 0, ph), mode='replicate') if ph or pw else x


def aug_gpu(x, y):
    """x uint8 B,H,W,3 / y B,H,W → 무작위 배율(0.85~1.2)·320×512 자르기·밝기·대비"""
    x, y = x.permute(0, 3, 1, 2).float() / 255, (y > 0).float()[:, None]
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
    bce = F.binary_cross_entropy_with_logits(lo, y, pos_weight=torch.tensor(4., device=lo.device))
    p = torch.sigmoid(lo)
    d = 1 - (2 * (p * y).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
    return bce + d.mean()


def train(fold, minutes, bs, chunk, lr0):
    meta = pickle.load(open(f'{D}/meta.pkl', 'rb'))
    fo = np.array([m[2] for m in meta])
    tr, va = np.where((fo != fold) & (fo != -1))[0], np.where(fo == fold)[0][::6]
    print('train', len(tr), 'val', len(va), flush=True)
    net = tp.solid_net().to(DEV).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=lr0, weight_decay=1e-4)
    dl_va = DataLoader(DS(va, False), batch_size=8, num_workers=2)

    def validate():
        net.eval()
        I = U = 0
        with torch.no_grad():
            for x, y in dl_va:
                p = (net(pad16(x.permute(0, 3, 1, 2).float().div(255).to(DEV)))[:, :, :H, :W] > 0).cpu()
                g = (y > 0)[:, None]
                I, U = I + (p & g).sum().item(), U + (p | g).sum().item()
        net.train()
        return I / max(U, 1)

    budget, t0, seen, ep, done = minutes * 60, time.time(), 0, 0, False
    net.train()
    while not done:
        ep += 1
        dl = DataLoader(DS(np.random.choice(tr, chunk, replace=False), True), batch_size=bs, shuffle=True, num_workers=4, drop_last=True)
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
        print(f'ep {ep} {seen / (time.time() - t0):.1f}img/s t={(time.time() - t0) / 60:.1f}m imgs={seen} lr={lr:.5f} '
              f'loss={tl / max(n, 1):.4f} valIoU={validate():.4f}', flush=True)
    out = f'{D}/unet_f{fold}.pt'
    torch.save(net.state_dict(), out)
    if fold == -1:
        shutil.copy(out, os.path.join(tp.HERE, 'lane_seg.pt'))
    print('saved', out, f'{(time.time() - t0) / 60:.1f}분')


def mask_to_lines(prob, thr=0.5):
    """확률 맵(640×360) → 폴리라인 목록 (1280×720 기준). 연결 요소마다 4px 간격 행의 가운데 x"""
    n, lab, st, _ = cv2.connectedComponentsWithStats((prob > thr).astype(np.uint8), connectivity=8)
    out = []
    for c in range(1, n):
        if st[c, cv2.CC_STAT_AREA] < MIN_AREA:
            continue
        y0, h = st[c, cv2.CC_STAT_TOP], st[c, cv2.CC_STAT_HEIGHT]
        if h < 6 and st[c, cv2.CC_STAT_WIDTH] < 12:
            continue
        pts = [(np.median(xs), y) for y in range(y0, y0 + h, 4) if len(xs := np.where(lab[y] == c)[0])]
        if len(pts) >= 2:
            out.append(np.array(pts, float) * 2 + 1)
    return out


class FrameDS(Dataset):
    def __init__(s, items):
        s.items = items

    def __len__(s):
        return len(s.items)

    def __getitem__(s, i):
        im = cv2.resize(cv2.imread(s.items[i][2]), (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        return torch.from_numpy(np.ascontiguousarray(im)), i


def predict(fold):
    F_ = folds()
    fr, _ = clip_dirs()
    clips = sorted(c for c, f in F_.items() if f == fold)
    items = [(c, frame_num(p), p) for c in clips for p in sorted(glob.glob(fr[c] + '/*.jpg'))]
    print(len(clips), '클립', len(items), '프레임', flush=True)
    net = tp.solid_net().to(DEV)
    net.load_state_dict(torch.load(f'{D}/unet_f{fold}.pt', map_location=DEV))
    net.eval()
    pred, t0 = {c: {} for c in clips}, time.time()
    with torch.no_grad():
        for x, idx in DataLoader(FrameDS(items), batch_size=16, num_workers=6):
            p = torch.sigmoid(net(pad16(x.permute(0, 3, 1, 2).float().div(255).to(DEV))))[:, 0, :H, :W].cpu().numpy()
            for pi, i in zip(p, idx.tolist()):
                pred[items[i][0]][items[i][1]] = mask_to_lines(pi)
    pickle.dump(pred, open(f'{D}/pred_f{fold}.pkl', 'wb'))
    print(f'예측 {len(items)}장 {time.time() - t0:.0f}초')


def merge():
    out = {}
    for f in range(5):
        out.update(pickle.load(open(f'{D}/pred_f{f}.pkl', 'rb')))
    pickle.dump(out, open(os.path.join(tp.HERE, 'lane_solid_oof.pkl'), 'wb'))
    print('lane_solid_oof.pkl', len(out), '클립')


if __name__ == '__main__':
    cmd = next((x for x in sys.argv[1:] if not x.startswith('--')), '')
    fold = int(R.opt('fold') or 0)
    if '--check' in sys.argv:       # 겹 나눔이 예전 lane_folds.json 과 같은지 (인자 = json 경로)
        ref = {R.nf(k): v for k, v in json.load(open(cmd)).items()}
        mine = folds()
        print('겹 일치', sum(mine.get(k) == v for k, v in ref.items()), '/', len(ref), '| 내 클립', len(mine))
    elif cmd == 'build':
        build()
    elif cmd == 'train':
        train(fold, float(R.opt('minutes') or 58), int(R.opt('bs') or 16), int(R.opt('chunk') or 1500), float(R.opt('lr') or 2e-3))
    elif cmd == 'predict':
        predict(fold)
    elif cmd == 'merge':
        merge()
    else:
        print(__doc__)
