import pytest

from analysis import (DAY_ORDER, analyse, by_category, by_day_of_week,
                      by_location, load_readings, location_by_hour, overall,
                      weekday_vs_weekend)


def test_analyse_returns_none_for_an_empty_database(app):
    assert analyse() is None


def test_analyse_returns_every_section(readings):
    result = analyse()
    assert set(result) == {
        "overall", "by_location", "by_hour", "by_day_of_week",
        "by_category", "weekday_vs_weekend", "location_by_hour",
    }


def test_load_readings_derives_the_day_and_the_weekend_flag(readings):
    frame = load_readings()
    assert len(frame) == 7

    saturday = frame[frame["recorded_date"].astype(str) == "2026-07-11"]
    assert set(saturday["day_of_week"]) == {"Saturday"}
    assert saturday["is_weekend"].all()

    monday = frame[frame["recorded_date"].astype(str) == "2026-07-06"]
    assert set(monday["day_of_week"]) == {"Monday"}
    assert not monday["is_weekend"].any()


def test_overall_figures(readings):
    result = overall(load_readings())
    assert result["readings"] == 7
    assert result["locations"] == 2
    assert result["days"] == 2
    assert result["first_hour"] == 9
    assert result["last_hour"] == 11
    assert result["mean"] == pytest.approx(402 / 7)
    assert result["min"] == 40.0
    assert result["max"] == 80.0
    assert result["noisiest_hour"] == 11
    assert result["sources"] == [("manual", 1), ("synthetic", 6)]


def test_by_location_is_quietest_first(readings):
    rows = by_location(load_readings())
    assert [row["location"] for row in rows] == ["Quiet Room", "Loud Road"]

    quiet, loud = rows
    assert quiet["count"] == 3
    assert quiet["mean"] == pytest.approx(42.0)
    assert loud["count"] == 4
    assert loud["mean"] == pytest.approx(69.0)


def test_by_location_finds_the_hour_a_location_is_quietest(readings):
    rows = {row["location"]: row for row in by_location(load_readings())}
    assert rows["Loud Road"]["quietest_hour"] == 11


def test_by_day_of_week_covers_the_whole_week_monday_first(readings):
    rows = by_day_of_week(load_readings())
    assert [row["day_of_week"] for row in rows] == DAY_ORDER

    monday = rows[0]
    assert monday["count"] == 5
    assert monday["mean"] == pytest.approx(55.6)


def test_by_category_groups_the_kinds_of_place(readings):
    rows = by_category(load_readings())
    assert [row["category"] for row in rows] == ["Library", "Roadside"]
    assert rows[0]["locations"] == 1
    assert rows[0]["mean"] == pytest.approx(42.0)


def test_weekday_vs_weekend_reports_the_change(readings):
    rows = {row["location"]: row for row in weekday_vs_weekend(load_readings())}

    quiet = rows["Quiet Room"]
    assert quiet["weekday"] == pytest.approx(41.0)
    assert quiet["weekend"] == pytest.approx(44.0)
    assert quiet["change"] == pytest.approx(3.0)


def test_weekday_vs_weekend_is_empty_without_both(readings):
    frame = load_readings()
    weekdays_only = frame[~frame["is_weekend"]]
    assert weekday_vs_weekend(weekdays_only) == []


def test_location_by_hour_judges_each_cell_with_the_shared_rule(readings):
    table = location_by_hour(load_readings())
    assert table["hours"] == [9, 10, 11]

    rows = {row["location"]: row["cells"] for row in table["rows"]}

    assert rows["Quiet Room"][0] == {"mean": pytest.approx(42.0), "suitable": True}
    assert rows["Loud Road"][0] == {"mean": pytest.approx(70.0), "suitable": False}


def test_location_by_hour_leaves_an_unmeasured_hour_empty(readings):
    rows = {row["location"]: row["cells"] for row in location_by_hour(load_readings())["rows"]}
    assert rows["Quiet Room"][2] is None
    assert rows["Loud Road"][2]["mean"] == pytest.approx(66.0)