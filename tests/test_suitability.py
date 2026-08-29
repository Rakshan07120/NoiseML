import config
from suitability import is_suitable

THRESHOLD = config.STUDY_NOISE_THRESHOLD_DB


def test_clearly_quiet_is_suitable():
    assert is_suitable(30.0) is True


def test_clearly_loud_is_not_suitable():
    assert is_suitable(95.0) is False


def test_exactly_on_the_threshold_is_suitable():
    assert is_suitable(THRESHOLD) is True


def test_just_below_the_threshold_is_suitable():
    assert is_suitable(THRESHOLD - 0.1) is True


def test_just_above_the_threshold_is_not_suitable():
    assert is_suitable(THRESHOLD + 0.1) is False


def test_verdict_changes_when_the_configured_threshold_changes(monkeypatch):
    level = 60.0
    assert is_suitable(level) is False

    monkeypatch.setattr(config, "STUDY_NOISE_THRESHOLD_DB", 70.0)
    assert is_suitable(level) is True