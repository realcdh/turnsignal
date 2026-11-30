from datetime import datetime, timedelta

LANE = 'lane_change_no_signal'


def ids(res):
    return [c['id'] for c in res.json()['items']]


def test_list_filters(client, add_case):
    a = add_case()
    b = add_case(type=LANE, region='서초구', status='approved', verdict='깜빡이 미점등')
    c = add_case(region='송파구', status='held', ago=timedelta(days=10))
    assert set(ids(client.get('/api/cases', params={'type': LANE}))) == {b}
    assert set(ids(client.get('/api/cases', params={'status': ['approved', 'held']}))) == {b, c}
    assert set(ids(client.get('/api/cases', params={'region': ['강남구', '송파구']}))) == {a, c}
    assert set(ids(client.get('/api/cases', params={'days': 7}))) == {a, b}
    assert set(ids(client.get('/api/cases', params={'q': '깜빡이'}))) == {b}


def test_days_boundary(client, add_case):
    inside = add_case(ago=timedelta(hours=23, minutes=59))
    add_case(ago=timedelta(hours=24, minutes=1))
    assert ids(client.get('/api/cases', params={'days': 1})) == [inside]


def test_sort_and_pagination(client, add_case):
    low = add_case(confidence=0.5, ago=timedelta(days=3))
    high = add_case(confidence=0.9, ago=timedelta(days=1))
    done = add_case(confidence=0.99, status='approved', ago=timedelta(days=2))
    assert ids(client.get('/api/cases')) == [high, low, done]
    assert ids(client.get('/api/cases?sort=confidence')) == [done, high, low]
    assert ids(client.get('/api/cases?sort=newest')) == [high, done, low]
    assert ids(client.get('/api/cases?sort=oldest')) == [low, done, high]
    r = client.get('/api/cases?size=2&page=2&sort=newest')
    assert r.json()['total'] == 3 and ids(r) == [low]


def test_status_rules(client, add_case):
    cid = add_case()
    url = f'/api/cases/{cid}/status'
    for status in ('rejected', 'held'):
        assert client.patch(url, json={'status': status, 'reason': '  '}).status_code == 422
    assert client.patch(url, json={'status': 'pending'}).status_code == 409
    r = client.patch(url, json={'status': 'rejected', 'reason': '근거 부족', 'actor': '김담당'})
    assert r.status_code == 200
    assert r.json()['history'][0]['actor'] == '김담당'
    assert r.json()['memos'][0]['kind'] == 'reason'
    assert client.patch('/api/cases/999/status', json={'status': 'approved'}).status_code == 404


def test_memo(client, add_case):
    cid = add_case()
    assert client.post(f'/api/cases/{cid}/memos', json={'body': ' '}).status_code == 422
    r = client.post(f'/api/cases/{cid}/memos', json={'body': ' 확인 '})
    assert r.status_code == 201 and r.json()['memos'][0]['body'] == '확인'
    assert client.post('/api/cases/999/memos', json={'body': 'x'}).status_code == 404


def test_detail_flags(client, add_case):
    real, demo = add_case(), add_case(video_id='demo0')
    assert client.get(f'/api/cases/{real}').json()['is_demo'] is False
    d = client.get(f'/api/cases/{demo}').json()
    assert d['is_demo'] is True and d['clip_fps'] is None and d['has_clip'] is False
    assert client.get(f'/api/cases/{real}/clip').status_code == 404


def test_stats(client, add_case):
    add_case()
    add_case(type=LANE, status='approved', region='서초구')
    add_case(ago=timedelta(days=10), video_id='demo0')
    s = client.get('/api/stats').json()
    assert (s['total'], s['processed'], s['pending_over_7d'], s['demo_count']) == (3, 1, 1, 1)
    assert s['process_rate'] == 0.333
    assert sum(r['n'] for r in s['by_hour']) == 3
    assert sum(r['n'] for r in s['by_region_weekday']) == 3

    f = client.get('/api/stats', params={'region': '서초구'}).json()
    assert f['total'] == 1 and f['pending_over_7d'] == 0 and f['by_type'] == [{'type': LANE, 'n': 1}]
    assert client.get('/api/stats', params={'status': 'approved', 'days': 1}).json()['total'] == 1
    assert client.get('/api/stats', params={'region': '없는구'}).json()['total'] == 0


def test_stats_hour_weekday(client):
    import db
    db.execute("INSERT INTO cases(type,region,occurred_at,created_at) VALUES('signal_violation','강남구',"
               "'2026-11-29T07:30:00','x')")
    s = client.get('/api/stats').json()
    assert s['by_hour'] == [{'hour': 7, 'n': 1}]
    assert s['by_region_weekday'] == [{'region': '강남구', 'weekday': 0, 'n': 1}]   # 2026-11-29 는 일요일
    assert datetime(2026, 11, 29).weekday() == 6


def test_interrupted_job_marked_error(client):
    import db
    import main
    from fastapi.testclient import TestClient
    db.execute("INSERT INTO videos(id,filename,path,status,created_at) VALUES('v1','a.mp4','p','running','x')")
    with TestClient(main.app) as again:
        assert again.get('/api/videos/v1').json()['status'] == 'error'
