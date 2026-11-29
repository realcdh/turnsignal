"""신호위반 판정 모델(rl_model.json) 학습 — 개발용. 실행에는 scikit-learn 필요 (프로그램 실행에는 불필요)

  .venv/bin/python train_rl_model.py full_straight full_left full_lane_all [--lights=light_states_oof.pkl]

- 각 폴더 = eval_71555.py 결과 (runs/<클립>/scan.pkl). 진로변경 클립은 신호위반 없는 정상 표본으로 사용
- 정답: 라벨의 '신호 위반 차량' 박스와 IoU 0.3 이상으로 2프레임 이상 겹친 궤적 (eval_71555.gt_track_ids)
- 교차검증은 '같은 사건' 묶음 단위: 장면이 거의 같은 클립(한 사건을 여러 클립으로 자른 것) + 클립 번호 50개 구간.
  같은 사건이 학습·시험에 동시에 들어가 수치가 부풀려지는 것을 막음
- 분모 = 정답 박스가 있는 모든 신호위반 클립 (궤적이 하나도 없거나 스캔이 실패한 클립 포함)
"""
import collections
import glob
import json
import os
import sys
import unicodedata

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import GroupKFold

import eval_71555 as E
import turnsignal_app as tp

nf = lambda s: unicodedata.normalize('NFC', s)
FRAMES = {nf(os.path.basename(x)): x for x in glob.glob('aihub/vs71555*/*/*/*')}
PARAMS = dict(n_estimators=500, max_depth=4, learning_rate=0.03, subsample=0.7, max_features=0.3, min_samples_leaf=20,
              random_state=0)   # 1000트리·0.05 + 빨간불 통과 구간만 학습: 교차검증 +3%p 였으나 보류셋 71% → 70% 로 효과 없어 안 씀
GROUPS = os.path.join(tp.HERE, 'clip_groups.json')


def scene_groups(names):
    """장면이 거의 같은 신호위반 클립끼리 묶음 (프레임 6장 32×18 썸네일 상관 0.97 이상이 2쌍 이상) + 클립 번호 50개 구간"""
    if os.path.exists(GROUPS):
        g = json.load(open(GROUPS))
        if set(names) <= set(g):
            return g
    vecs, owner = [], []
    for k, n in enumerate(names):
        fr = sorted(glob.glob(FRAMES[n] + '/*.jpg'))
        for i in np.linspace(0, len(fr) - 1, 6).astype(int):
            v = cv2.resize(cv2.imread(fr[i], 0), (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
            v -= v.mean()
            vecs.append(v / (np.linalg.norm(v) + 1e-6))
            owner.append(k)
    V, owner = np.array(vecs), np.array(owner)
    par = list(range(len(names)))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    pairs = collections.Counter()
    for s in range(0, len(V), 2000):
        i, j = np.nonzero(V[s:s + 2000] @ V.T > 0.97)
        pairs.update((a, b) for a, b in zip(owner[s + i], owner[j]) if a < b)
    for (a, b), c in pairs.items():
        if c >= 2 and '진로변경' not in names[a] + names[b]:   # 터널 벽처럼 서로 다른 곳도 비슷해 보이는 정상 클립은 번호 구간만
            par[find(a)] = find(b)
    block = {}
    for k, n in enumerate(names):                     # 번호가 가까운 클립 = 같은 날 같은 주행일 수 있음
        key = (n.split('_')[1], int(n.rsplit('_', 1)[1]) // 50)
        if key in block:
            par[find(k)] = find(block[key])
        block.setdefault(key, k)
    g = {n: int(find(k)) for k, n in enumerate(names)}
    json.dump(g, open(GROUPS, 'w'), ensure_ascii=False)
    return g


def clip_folds(names, grp, k=5):
    """클립 → 교차검증 겹 번호 (같은 묶음은 같은 겹). 신호등 CNN 학습(train_light_cnn.py)과 같은 나눔을 씀"""
    names = sorted(names)
    fold = {}
    for f, (_, te) in enumerate(GroupKFold(k).split(names, groups=[grp[n] for n in names])):
        fold.update({names[i]: f for i in te})
    return fold


def clip_info(clip, df):
    """(정답 궤적 id, 위반차 조각일 수 있는 궤적 id, 조건 dict). 진로변경 클립은 정답 없음"""
    neg = '진로변경' in clip
    kind = '진로변경위반' if neg else '신호위반'
    lab = glob.glob(f'aihub/l71555/{kind}/*/{clip}')[0]
    j = json.load(open(sorted(glob.glob(lab + '/*.json'))[0]))
    c = {k: nf(v) for k, v in j.get('condition', {}).items()}
    info = dict(clip=clip, neg_clip=neg, night=c.get('DayNights') == '야간', weather=c.get('Weather', ''),
                sub=clip.split('_')[1])
    if neg:
        return set(), set(), dict(info, has_gt=False, moto=False)
    gt, _ = E.gt_boxes(lab, nf(E.VIOL['신호위반']))
    tall = [(b[3] - b[1]) > (b[2] - b[0]) for bs in gt.values() for b in bs]
    idx = E.frame_index(FRAMES[clip])
    ids = E.gt_track_ids(gt, df, idx)
    amb = E.gt_track_ids(gt, df, idx, min_hits=1, min_iou=0.1) - ids   # 정답 박스에 닿기만 한 궤적 = 위반차가 끊긴 조각일 수 있음
    return ids, amb, dict(info, has_gt=bool(gt), moto=bool(tall) and np.mean(tall) > .5, tracked=bool(ids))


def build(dirs, light_states=None):
    """light_states: {클립: 신호등 행별 색} — 주면 scan.pkl 의 색 판정을 이것으로 바꿔 씀 (CNN 교차검증용)"""
    rows, clips = [], []
    for d in dirs:
        for pkl in sorted(glob.glob(f'{d}/runs/*/scan.pkl')):
            clip = os.path.basename(os.path.dirname(pkl))
            _, (df, _, _, meta) = pd.read_pickle(pkl)
            meta = dict(meta)
            if light_states is not None and clip in light_states:
                meta['lights'] = meta['lights'].assign(state=light_states[clip])
            if 'bg' not in meta:                      # 배경 움직임이 없는 예전 스캔: mp4 에서 계산해 저장
                meta['bg'] = tp.video_bg(f'{d}/mp4/{clip}.mp4', df, meta['fps'])
                z = pd.read_pickle(pkl)
                z[1][3]['bg'] = meta['bg']
                pd.to_pickle(z, pkl)
            pos, amb, info = clip_info(clip, df)
            clips.append(info)
            rl = dict(zip(['state', 'box', 'line'], tp.signal_timeline(meta.get('lights', pd.DataFrame()), meta)))
            t = tp.track_features(df, meta, rl)
            if len(t):
                rows.append(t.assign(y=t.id.isin(pos).astype(int), amb=t.id.isin(amb), clip=clip, neg_clip=info['neg_clip']))
        for f in glob.glob(f'{d}/summary*.csv'):        # 스캔 실패 클립도 분모에 포함
            s = pd.read_csv(f)
            if 'failed' in s:
                clips += [dict(clip=c, neg_clip='진로변경' in c, has_gt=g > 0, failed=True)
                          for c, g in zip(s[s.failed == True]['clip'], s[s.failed == True].gt_frames)]
    return pd.concat(rows, ignore_index=True), pd.DataFrame(clips).drop_duplicates('clip')


def export(m, features=tp.RL_FEATURES):
    trees = []
    for est in m.estimators_[:, 0]:
        t = est.tree_
        trees.append(dict(feature=t.feature.tolist(), threshold=t.threshold.tolist(),
                          left=t.children_left.tolist(), right=t.children_right.tolist(),
                          value=t.value[:, 0, 0].tolist()))
    p = m.init_.class_prior_[1]
    return dict(features=features, init=float(np.log(p / (1 - p))), lr=m.learning_rate,
                depth=m.max_depth, trees=trees)


def report(a, clips, flag, name):
    pos = clips[~clips.neg_clip & clips.has_gt]
    neg = clips[clips.neg_clip]
    hit = set(a[flag & (a.y == 1)]['clip'])
    other = a[flag & (a.y == 0) & ~a.neg_clip & ~a.amb]
    fa = set(a[flag & a.neg_clip]['clip'])
    print(f'{name}: 검출 {len(hit & set(pos["clip"]))}/{len(pos)} ({len(hit & set(pos["clip"])) / len(pos):.0%})'
          f' | 위반클립 속 다른 차 {len(other) / len(pos) * 100:.0f}건/100클립 | 정상클립 오탐 {len(fa)}/{len(neg)} ({len(fa) / len(neg):.1%})')
    for col, lab in [('sub', '유형'), ('night', '야간'), ('moto', '이륜차'), ('tracked', '위반차 추적됨')]:
        parts = []
        for v, g in pos.groupby(col):
            parts.append(f'{v}: {g["clip"].isin(hit).mean():.0%} (n={len(g)})')
        print(f'   {lab} — ' + ' | '.join(parts))


def opt(name):
    v = [x.split('=', 1)[1] for x in sys.argv[1:] if x.startswith(f'--{name}=')]
    return v[0] if v else None


if __name__ == '__main__':
    # --holdout=holdout_clips.json : 이 클립들은 교차검증·학습에서 뺌. rl_model.json 은 덮어쓰지 않음
    #   --final 을 함께 주면 보류셋을 채점 (개선 라운드 끝에 한 번만)
    args = [x for x in sys.argv[1:] if not x.startswith('--')]
    states = pd.read_pickle(opt('lights')) if opt('lights') else None   # 예: light_states_oof.pkl (CNN 교차검증 색)
    a, clips = build(args, states)
    hold = set(json.load(open(opt('holdout')))) if opt('holdout') else set()
    ah, ch = a[a['clip'].isin(hold)], clips[clips['clip'].isin(hold)]
    a, clips = a[~a['clip'].isin(hold)].reset_index(drop=True), clips[~clips['clip'].isin(hold)]
    grp = scene_groups(sorted(set(clips['clip']) | hold))
    cfold = clip_folds(clips['clip'], grp)
    fold = a['clip'].map(cfold).to_numpy()
    X, y = a[tp.RL_FEATURES].fillna(0).to_numpy(float), a.y.to_numpy()
    gate = (a.dur_red > tp.CFG['rl_min_red_sec']).to_numpy()
    p = np.zeros(len(a))
    for f in range(5):
        tr, te = fold != f, fold == f
        p[te] = GradientBoostingClassifier(**PARAMS).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    print(f'묶음 {len({grp[c] for c in clips["clip"]})}개 (클립 {len(clips)}개, 시험 보류 {len(ch)}개)')
    th = tp.CFG['rl_threshold']
    for t_ in (0.54, th):
        report(a, clips, (p >= t_) & gate, f'교차검증 기준 {t_}')
    for f in range(5):                                # 겹별 (한 묶음이 큰 겹은 흔들림이 큼)
        cf = clips[clips['clip'].map(cfold) == f]
        pos = cf[~cf.neg_clip & cf.has_gt]['clip']
        hit = set(a['clip'][(p >= th) & gate & (a.y == 1) & (fold == f)])
        print(f'   겹 {f}: 위반 {len(pos)}클립 검출 {pos.isin(hit).mean():.0%}')
    m = GradientBoostingClassifier(**PARAMS).fit(X, y)
    if hold:
        if '--final' not in sys.argv:
            sys.exit('보류셋 제외 교차검증만 함 (채점은 --final)')
        Xh = ah[tp.RL_FEATURES].fillna(0).to_numpy(float)
        ph = m.predict_proba(Xh)[:, 1]
        report(ah, ch, pd.Series((ph >= th) & (ah.dur_red > tp.CFG['rl_min_red_sec']).to_numpy(), ah.index), f'시험 보류셋 기준 {th}')
        sys.exit()
    model = export(m)
    assert np.allclose(tp.rl_score(X, model), m.predict_proba(X)[:, 1], atol=1e-4)   # 내보낸 트리 = sklearn 결과
    json.dump(model, open(os.path.join(tp.HERE, 'rl_model.json'), 'w'))
    print('저장: rl_model.json', len(model['trees']), '트리')
