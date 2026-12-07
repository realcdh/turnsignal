import os
import sys
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import db      # noqa: E402
import main    # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(db, 'DATA_DIR', str(tmp_path))
    monkeypatch.setattr(db, 'DB_PATH', str(tmp_path / 'app.db'))
    monkeypatch.setenv('SEED_DEMO', '0')
    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def add_case(client):
    def add(type='signal_violation', status='pending', region='강남구', confidence=0.6, ago=timedelta(hours=1),
            video_id='abc123', verdict='적색 신호 위반'):
        at = (datetime.now() - ago).isoformat(timespec='seconds')
        return db.execute(
            'INSERT INTO cases(video_id,type,verdict,description,confidence,region,occurred_at,status,created_at) '
            'VALUES(?,?,?,?,?,?,?,?,?)', (video_id, type, verdict, '설명', confidence, region, at, status, at))
    return add
