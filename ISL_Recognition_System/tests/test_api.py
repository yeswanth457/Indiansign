from backend.server import app
from src.redis_store import RedisStateStore


def test_api_config_and_health():
    client = app.test_client()
    cfg = client.get("/api/config")
    assert cfg.status_code == 200
    data = cfg.get_json()
    assert "modes" in data
    assert data["languages"] == ["English", "Tamil"]

    health = client.get("/api/health")
    assert health.status_code in (200, 503)
    hdata = health.get_json()
    assert "redis_connected" in hdata
    assert "redis_telemetry" in hdata


def test_api_detect_rejects_empty_payload():
    client = app.test_client()
    resp = client.post("/api/detect", json={})
    assert resp.status_code == 400


def test_api_translate_english_to_tamil():
    client = app.test_client()
    resp = client.post("/api/translate", json={"text": "Hello how are you good thank you.", "language": "Tamil"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert "வணக்கம்" in data["translated"]
    assert "நன்று" in data["translated"]
    assert "நன்றி" in data["translated"]


def test_redis_store_cache_and_telemetry():
    store = RedisStateStore()
    store.set_json("isl:test:key", {"ok": True}, ttl_seconds=30)
    assert store.get_json("isl:test:key") == {"ok": True}
    store.push_landmark_frame("test_sess", {"num_hands": 1})
    store.record_telemetry(2.5)
    t = store.get_telemetry()
    assert t["frames_processed"] >= 1
