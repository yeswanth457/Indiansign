from src.early_decision import EarlyDecisionGate


def test_unknown_on_low_confidence():
    gate = EarlyDecisionGate(confidence_threshold=0.65, min_sequence_len=5, sustained_required=2)
    res = gate.evaluate(num_hands=1, buffer_len=10, predicted_sign="HELLO", confidence=0.40, now=1.0)
    assert res["state"] == "UNKNOWN"
    assert res["accepted"] is False


def test_sustained_and_cooldown_duplicate_prevention():
    gate = EarlyDecisionGate(confidence_threshold=0.65, min_sequence_len=5, sustained_required=2, cooldown_seconds=1.5)
    r1 = gate.evaluate(num_hands=1, buffer_len=10, predicted_sign="HELLO", confidence=0.90, now=1.0)
    assert r1["accepted"] is False  # Needs 2 consecutive frames
    r2 = gate.evaluate(num_hands=1, buffer_len=10, predicted_sign="HELLO", confidence=0.92, now=1.2)
    assert r2["accepted"] is True
    r3 = gate.evaluate(num_hands=1, buffer_len=10, predicted_sign="HELLO", confidence=0.95, now=1.5)
    assert r3["accepted"] is False  # Cooldown prevents duplicate
    assert "Cooldown" in r3["reason"]
