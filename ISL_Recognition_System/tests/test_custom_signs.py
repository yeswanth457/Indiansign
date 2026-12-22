import os
import tempfile
from src.custom_signs import CustomSignStore, sanitize_sign_key
from backend.server import app


def _dummy_hand(offset=0.0):
    return [{
        "label": "Right",
        "confidence": 0.95,
        "landmarks": [
            {"x": 0.5 + 0.01 * i + offset, "y": 0.5 - 0.015 * i, "z": -0.002 * i}
            for i in range(21)
        ],
    }]


def test_sanitize_sign_key():
    assert sanitize_sign_key("Good Morning!") == "GOOD_MORNING"
    assert sanitize_sign_key("  my   name  ") == "MY_NAME"


def test_custom_sign_store_crud_and_matching():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "custom_signs.json")
        store = CustomSignStore(path=path)

        rec = store.upsert_sign(
            name="Good Morning",
            tamil="காலை வணக்கம்",
            description="Open palm wave",
            category="Greeting",
            emoji="🌅",
        )
        assert rec["key"] == "GOOD_MORNING"
        assert rec["sample_count"] == 0

        rec = store.add_sample("GOOD_MORNING", _dummy_hand(0.0))
        assert rec["sample_count"] == 1

        matched_key, conf = store.match_hands(_dummy_hand(0.0))
        assert matched_key == "GOOD_MORNING"
        assert conf >= 0.90

        ta_map = store.get_tamil_translations()
        assert ta_map["Good Morning"] == "காலை வணக்கம்"

        assert store.delete_sign("GOOD_MORNING") is True
        assert store.list_signs() == []


def test_custom_sign_api_roundtrip():
    client = app.test_client()
    r = client.post("/api/custom_signs", json={
        "name": "Test Wave",
        "tamil": "வணக்கம் சோதனை",
        "description": "Temporary test sign",
        "emoji": "👋",
    })
    assert r.status_code == 200
    data = r.get_json()
    key = data["sign"]["key"]
    assert key == "TEST_WAVE"

    listed = client.get("/api/custom_signs").get_json()["signs"]
    assert any(s["key"] == "TEST_WAVE" for s in listed)

    cfg = client.get("/api/config").get_json()
    assert "TEST_WAVE" in cfg["gesture_guide"]["sentence"]

    # Alter (PATCH) name, Tamil translation, and enabled toggle
    patched = client.patch(f"/api/custom_signs/{key}", json={
        "name": "Test Wave Updated",
        "tamil": "வணக்கம் புதியது",
        "enabled": False,
    })
    assert patched.status_code == 200
    p_sign = patched.get_json()["sign"]
    assert p_sign["name"] == "Test Wave Updated"
    assert p_sign["enabled"] is False

    # Sample management endpoints
    u = client.delete(f"/api/custom_signs/{key}/samples/last")
    assert u.status_code == 200
    c = client.delete(f"/api/custom_signs/{key}/samples")
    assert c.status_code == 200
    assert c.get_json()["sign"]["sample_count"] == 0

    # Clean up temporary test sign
    d = client.delete(f"/api/custom_signs/{key}")
    assert d.status_code == 200
