"""차선 변경 후보 채점 모델(lane_model.json) 학습 — 개발용. scikit-learn 필요 (프로그램 실행에는 불필요)

  .venv/bin/python train_lane_model.py full_lane_all --solid=lane_solid_oof.pkl [--holdout=holdout_clips.json [--final]]

- 후보 = 궤적 단위: 가로 이동 후보(find_events)가 있거나 흰 실선을 넘은 궤적. 정답 = 라벨의 '진로변경 위반 차량' 박스와 겹친 궤적
- --solid: 클립별 실선 분할 예측 {클립: {AI Hub 프레임 번호: [폴리라인]}} (train_lane_seg.py, 1280×720 기준 좌표).
  교차검증 땐 겹 밖에서 학습한 분할 모델의 예측(OOF)을 써야 실제 성능과 같아짐
- 교차검증은 train_rl_model 과 같은 묶음 단위. 다른 차 = 위반차가 아닌 궤적의 채택 (라벨 없는 실제 변경 포함).
  위반 없는 클립 오신고 = 정답 궤적을 뺀 클립에서 다른 궤적이 기준을 넘는 비율 (위반 없는 영상이 거의 없어 모사)
- --holdout: 보류셋은 학습·교차검증에서 빼고 lane_model.json 은 덮어쓰지 않음. --final 이면 보류셋 채점
"""
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

import eval_71555 as E
import train_rl_model as R
import turnsignal_app as tp

PARAMS = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, min_samples_leaf=10, random_state=0)


SOLID = {}


def clip_cands(pkl):
    clip = os.path.basename(os.path.dirname(pkl))
    _, (df, lanes_raw, _, meta) = pd.read_pickle(pkl)
    meta = dict(meta)
    idx = E.frame_index(R.FRAMES[clip])         # AI Hub 프레임 번호 → 스캔 프레임
    sx, sy = meta['W'] / 1280, meta['H'] / 720
    meta['solid'] = {idx[k]: [(p - 1) * [sx, sy] for p in v] for k, v in SOLID.get(R.nf(clip), {}).items() if k in idx}
    lab = glob.glob(f'aihub/l71555/진로변경위반/*/{clip}')[0]
    gt, _ = E.gt_boxes(lab, R.nf(E.VIOL['진로변경위반']))
    vx = tp.vanishing_x(lanes_raw, meta)
    d_all, t = tp.add_lateral(df, vx, meta)
    ids = E.gt_track_ids(gt, d_all, idx)
    x = tp.lane_tracks(tp.find_events(t, meta, tp.ego_lane_changes(lanes_raw, meta)), d_all, t, meta)
    info = dict(clip=clip, has_gt=bool(gt))
    return (x.assign(clip=clip, y=x.id.isin(ids).astype(int)) if len(x) else None), info


def setcfg(over, solid=None):
    tp.CFG.update(over)       # Pool initializer (macOS spawn 은 작업자가 모듈을 새로 import 해서 바깥 변경이 안 넘어감)
    if solid:
        SOLID.update(pd.read_pickle(solid))


def report(a, clips, p, th, name):
    pos = clips[clips.has_gt]['clip']
    fl = p >= th
    hit = set(a['clip'][fl & (a.y == 1)])
    neg = pd.Series(np.where(a.y == 0, p, 0)).groupby(a['clip'].to_numpy()).max().reindex(clips['clip']).fillna(0)
    print(f'{name}: 위반차 검출 {pos.isin(hit).mean():.1%} (n={len(pos)}) | 다른 차 궤적 {(fl & (a.y == 0)).sum() / len(clips) * 100:.1f}/100클립'
          f' | 위반 없는 클립 오신고(모사) {(neg >= th).mean():.1%}')


if __name__ == '__main__':
    dirs = [x for x in sys.argv[1:] if not x.startswith('--')]
    # --set=min_shift=0.2,track_edge_sec=0.2 : 엔진 설정 바꿔 실험
    over = {k: float(v) for k, v in (x.split('=') for x in R.opt('set').split(','))} if R.opt('set') else {}
    setcfg(over)
    with Pool(8, setcfg, (over, R.opt('solid'))) as pool:
        out = pool.map(clip_cands, sorted(p for d in dirs for p in glob.glob(f'{d}/runs/*/scan.pkl')))
    a = pd.concat([r for r, _ in out if r is not None], ignore_index=True)
    clips = pd.DataFrame([c for _, c in out])
    hold = set(json.load(open(R.opt('holdout')))) if R.opt('holdout') else set()
    ah, ch = a[a['clip'].isin(hold)], clips[clips['clip'].isin(hold)]
    a, clips = a[~a['clip'].isin(hold)].reset_index(drop=True), clips[~clips['clip'].isin(hold)]
    fold = a['clip'].map(R.clip_folds(clips['clip'], R.scene_groups(sorted(json.load(open(R.GROUPS)))))).to_numpy()
    X, y = a[tp.TRACK_FEATURES].fillna(0).to_numpy(float), a.y.to_numpy()
    p = np.zeros(len(a))
    for f in range(5):
        p[fold == f] = GradientBoostingClassifier(**PARAMS).fit(X[fold != f], y[fold != f]).predict_proba(X[fold == f])[:, 1]
    print(f'후보 궤적 {len(a)}개 (정답 {y.sum()}), 클립 {len(clips)}개, 시험 보류 {len(ch)}개')
    for th in sorted({tp.CFG['lane_threshold'], *(float(x) for x in (R.opt('th') or '').split(',') if x)}):
        report(a, clips, p, th, f'교차검증 기준 {th}')
    m = GradientBoostingClassifier(**PARAMS).fit(X, y)
    if hold:
        if '--final' in sys.argv:
            report(ah, ch, m.predict_proba(ah[tp.TRACK_FEATURES].fillna(0).to_numpy(float))[:, 1], tp.CFG['lane_threshold'],
                   '시험 보류셋')
        sys.exit()
    model = R.export(m, tp.TRACK_FEATURES)
    assert np.allclose(tp.rl_score(X, model), m.predict_proba(X)[:, 1], atol=1e-4)
    json.dump(model, open(os.path.join(tp.HERE, 'lane_model.json'), 'w'))
    print('저장: lane_model.json', len(model['trees']), '트리')
