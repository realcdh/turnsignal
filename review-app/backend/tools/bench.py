"""목록·통계 응답 시간 측정 (임시 DB 사용, 실제 데이터는 건드리지 않음)
  python tools/bench.py [건수]
"""
import os
import random
import sys
import tempfile
import time
from datetime import datetime, timedelta

os.environ.update(DATA_DIR=tempfile.mkdtemp(), SEED_DEMO='0')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient   # noqa: E402

import db      # noqa: E402
import main    # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
QUERIES = ['/api/cases', '/api/cases?sort=newest', '/api/cases?status=pending&region=강남구&days=7',
           '/api/cases?q=설명&page=100', '/api/stats', '/api/stats?region=강남구&days=30']

with TestClient(main.app) as c:
    rnd, now = random.Random(1), datetime.now()
    rows = []
    for i in range(N):
        at = (now - timedelta(minutes=rnd.randint(0, 60 * 24 * 90))).isoformat(timespec='seconds')
        rows.append((f'bench{i // 3}', rnd.choice(main.TYPES), '판정', '설명', rnd.random(),
                     rnd.choice(['강남구', '서초구', '송파구', '마포구']), at, rnd.choice(main.STATUSES), at))
    with db.connect() as conn:
        conn.executemany('INSERT INTO cases(video_id,type,verdict,description,confidence,region,occurred_at,status,'
                         'created_at) VALUES(?,?,?,?,?,?,?,?,?)', rows)
    print(f'{N}건, 5회 중앙값(ms)')
    for q in QUERIES:
        ts = []
        for _ in range(5):
            t = time.perf_counter()
            assert c.get(q).status_code == 200
            ts.append((time.perf_counter() - t) * 1000)
        print(f'{sorted(ts)[2]:7.1f}  {q}')
