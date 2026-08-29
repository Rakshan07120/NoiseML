from datetime import date

import pytest

import config
from ml.predict import (best_model_summary, hour_ranges, load_metrics,
                        model_ready, predict_noise, trained_categories,
                        training_coverage)
from models import Location, db
from suitability import is_suitable

needs_model = pytest.mark.skipif(
    not config.MODEL_PATH.exists(),
    reason="no trained model; run python ml/train_model.py",
)

MONDAY = date(2026, 7, 6)


def test_hour_ranges_collapses_a_run():
    assert hour_ranges([0, 1, 2, 3, 4, 5]) == ["00:00-05:00"]


def test_hour_ranges_names_a_single_hour_on_its_own():
    assert hour_ranges([3]) == ["03:00"]


def test_hour_ranges_keeps_separate_runs_apart():
    assert hour_ranges([0, 1, 22, 23]) == ["00:00-01:00", "22:00-23:00"]


def test_hour_ranges_of_nothing_is_nothing():
    assert hour_ranges([]) == []


def test_prediction_page_offers_the_training_command_without_a_model(
    client, monkeypatch, tmp_path
):
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "absent.joblib")

    html = client.get("/predict").get_data(as_text=True)
    assert "There is no trained model yet" in html
    assert "python ml/train_model.py" in html


def test_evaluation_page_survives_missing_metrics(client, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "METRICS_PATH", tmp_path / "absent.json")

    assert load_metrics() is None
    assert best_model_summary() is None
    assert client.get("/evaluate").status_code == 200


def test_predicting_without_a_model_returns_none(app, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "absent.joblib")
    assert model_ready() is False
    assert predict_noise("Quiet Room", MONDAY, 9) is None


@needs_model
def test_the_saved_model_predicts_a_plausible_level(app):
    known = trained_categories()
    location = known["location"][0]

    result = predict_noise(location, MONDAY, known["hour"][0])
    assert config.MIN_NOISE_DB <= result["noise_db"] <= config.MAX_NOISE_DB
    assert result["location"] == location
    assert result["day_of_week"] == "Monday"
    assert result["unseen"] == []


@needs_model
def test_the_same_question_gets_the_same_answer(app):
    location = trained_categories()["location"][0]
    first = predict_noise(location, MONDAY, 9)
    second = predict_noise(location, MONDAY, 9)
    assert first["noise_db"] == second["noise_db"]


@needs_model
def test_only_the_weekday_is_taken_from_the_date(app):
    location = trained_categories()["location"][0]
    one_monday = predict_noise(location, date(2026, 7, 6), 14)
    another_monday = predict_noise(location, date(2026, 7, 13), 14)
    assert one_monday["noise_db"] == another_monday["noise_db"]


@needs_model
def test_an_unseen_location_is_flagged_rather_than_failing(app):
    result = predict_noise("Nowhere At All", MONDAY, 9)
    assert result["unseen"] == ["location"]
    assert isinstance(result["noise_db"], float)


@needs_model
def test_an_unseen_hour_is_flagged_with_the_gap_it_falls_in(app):
    location = trained_categories()["location"][0]
    result = predict_noise(location, MONDAY, 3)
    assert result["unseen"] == ["hour"]
    assert result["untrained_hour_ranges"] == ["00:00-05:00"]


@needs_model
def test_coverage_reports_the_gap_in_the_data(app):
    coverage = training_coverage()
    assert coverage["missing_hour_count"] == 24 - len(coverage["hours"])
    assert len(coverage["days_of_week"]) == 7


@needs_model
def test_best_model_summary_comes_from_the_metrics_file(app):
    summary = best_model_summary()
    report = load_metrics()

    assert summary["name"] == report["selection"]["best_model"]
    assert summary["test"]["mae"] > 0
    assert 0.0 <= summary["test"]["r2"] <= 1.0


@needs_model
def test_the_prediction_page_gives_a_verdict(client, app):
    location_name = trained_categories()["location"][0]
    location = Location(name=location_name, category="Library")
    db.session.add(location)
    db.session.commit()

    response = client.post(
        "/predict",
        data={"location_id": location.id, "target_date": "2026-07-06", "hour": 14},
    )
    assert response.status_code == 200

    html = response.get_data(as_text=True)
    assert "Prediction" in html

    level = predict_noise(location_name, MONDAY, 14)["noise_db"]
    expected = ("Suitable for studying" if is_suitable(round(level, 1))
                else "Not suitable for studying")
    assert expected in html