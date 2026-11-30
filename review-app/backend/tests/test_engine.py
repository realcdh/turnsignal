"""어댑터 단위 테스트: 모델 없이 run() 반환 형태(열 이름)를 흉내 낸다"""
import pandas as pd
import pytest

pytest.importorskip('pandas')
import engine   # noqa: E402

CFG = {'sig_pre_sec': 4.0}


def test_to_cases(tmp_path):
    (tmp_path / 'signal.csv').write_text('frame,state,line_y\n' + ''.join(f'{i},RED,1\n' for i in range(200)))
    res = pd.DataFrame([
        dict(id=3, frame=300, sec=10.0, shift=-2.1, dir='L', signal='OFF', pulses=0, other_pulses=0, clip='a.mp4'),
        dict(id=4, frame=60, sec=2.0, shift=1.0, dir='R', signal='ON', pulses=4, other_pulses=0, clip='b.mp4'),
    ])
    red = pd.DataFrame([dict(id=7, frame=45, sec=1.5, rule='line', clip='c.mp4')])
    cases = engine.to_cases(res, {'fps': 30.0, 'red_light': red}, str(tmp_path), CFG)
    assert [c['type'] for c in cases] == ['signal_violation', 'lane_change_no_signal']   # ON 은 제외
    sig, lane = cases
    assert sig['clip_start'] == 1.5          # 영상 초반이라 앞부분이 잘림
    assert lane['clip_start'] == 4.5
    assert 0.5 < sig['confidence'] < 0.9
    assert lane['confidence'] == 0.85


def test_scores_are_monotonic_and_bounded():
    assert engine.lane_score('OFF', 0.8, 1) < engine.lane_score('OFF', 2.0, 0) <= 0.9
    assert engine.lane_score('WRONG_SIDE', 1.5, 0, 2) < engine.lane_score('WRONG_SIDE', 1.5, 0, 4)
    assert engine.red_score('away', 1) < engine.red_score('line', 1) < engine.red_score('line', 3)
    assert engine.lane_score('OFF') == 0.55 and engine.red_score('line', None) == 0.5
