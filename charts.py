import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import config
from analysis import DAY_ORDER, load_readings
from app import app
from suitability import is_suitable

INK = "#1f2933"
LINE = "#d5dde5"
PANEL = "#f5f7f9"
ACCENT = "#1f5f8b"
ACCENT_SOFT = "#8fb2c9"
GOOD = "#1f6f43"
BAD = "#97231f"

THRESHOLD_LABEL = f"study threshold {config.STUDY_NOISE_THRESHOLD_DB:g} dB"


def save(figure, filename):
    config.CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.CHARTS_DIR / filename

    figure.tight_layout()
    figure.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(figure)
    return path


def draw_by_location(frame):
    means = frame.groupby("location")["noise_db"].mean().sort_values()
    labels = list(means.index)
    values = [float(value) for value in means]
    positions = list(range(len(labels)))

    figure, axes = plt.subplots(figsize=(8, 4.6))
    axes.barh(
        positions,
        values,
        height=0.68,
        color=[GOOD if is_suitable(value) else BAD for value in values],
    )

    axes.set_yticks(positions)
    axes.set_yticklabels(labels)
    axes.invert_yaxis()

    axes.axvline(config.STUDY_NOISE_THRESHOLD_DB, color=INK, linestyle="--",
                 linewidth=1.1, label=THRESHOLD_LABEL)

    for position, value in zip(positions, values):
        axes.text(value - 0.8, position, f"{value:.1f}", color="white",
                  ha="right", va="center", fontsize=8.5)

    axes.set_xlim(0, max(values) * 1.08)
    axes.set_xlabel("Mean noise level (dB)")
    axes.set_title("Average noise level by location")
    axes.grid(True, axis="x", linewidth=0.4, alpha=0.4)
    axes.set_axisbelow(True)
    axes.legend(loc="upper right", framealpha=0.9)

    return save(figure, "average_by_location.png")


def draw_by_hour(frame):
    pivot = frame.pivot_table(
        index="hour", columns="location", values="noise_db", aggfunc="mean"
    ).sort_index()

    figure, axes = plt.subplots(figsize=(9, 4.8))

    for location in pivot.columns:
        axes.plot(pivot.index, pivot[location], marker="o", markersize=3,
                  linewidth=1.4, label=location)

    axes.axhline(config.STUDY_NOISE_THRESHOLD_DB, color=INK, linestyle="--",
                 linewidth=1.1, label=THRESHOLD_LABEL)

    axes.set_xticks(list(pivot.index))
    axes.set_xlabel("Hour of the day")
    axes.set_ylabel("Mean noise level (dB)")
    axes.set_title("Average noise level by hour, one line per location")
    axes.grid(True, linewidth=0.4, alpha=0.4)
    axes.set_axisbelow(True)

    axes.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8,
                framealpha=0.9)

    return save(figure, "average_by_hour.png")


def draw_distribution(frame):
    levels = frame["noise_db"]
    mean_level = float(levels.mean())

    suitable_share = 100.0 * levels.map(is_suitable).mean()

    figure, axes = plt.subplots(figsize=(8, 4.6))
    axes.hist(levels, bins=30, color=ACCENT, edgecolor="white", linewidth=0.6)

    axes.axvspan(config.STUDY_NOISE_THRESHOLD_DB, float(levels.max()) + 2,
                 color=BAD, alpha=0.08)
    axes.axvline(config.STUDY_NOISE_THRESHOLD_DB, color=BAD, linestyle="--",
                 linewidth=1.2, label=THRESHOLD_LABEL)
    axes.axvline(mean_level, color=INK, linewidth=1.1,
                 label=f"mean {mean_level:.1f} dB")

    axes.set_xlabel("Noise level (dB)")
    axes.set_ylabel("Number of readings")
    axes.set_title(f"Distribution of all {len(levels)} readings")
    axes.grid(True, axis="y", linewidth=0.4, alpha=0.4)
    axes.set_axisbelow(True)
    axes.legend(loc="upper right", framealpha=0.9)

    axes.text(0.015, 0.97,
              f"{suitable_share:.1f}% of readings are at or\n"
              f"below the threshold",
              transform=axes.transAxes, ha="left", va="top", fontsize=8.5,
              bbox={"facecolor": PANEL, "edgecolor": LINE})

    return save(figure, "level_distribution.png")


def draw_by_day_of_week(frame):
    means = (frame.groupby("day_of_week")["noise_db"].mean()
             .reindex(DAY_ORDER)
             .dropna())
    labels = list(means.index)
    values = [float(value) for value in means]
    positions = list(range(len(labels)))

    weekend_days = set(frame.loc[frame["is_weekend"], "day_of_week"])

    figure, axes = plt.subplots(figsize=(8, 4.4))
    axes.bar(
        positions,
        values,
        width=0.62,
        color=[ACCENT_SOFT if label in weekend_days else ACCENT
               for label in labels],
    )
    axes.set_xticks(positions)
    axes.set_xticklabels(labels)

    axes.axhline(config.STUDY_NOISE_THRESHOLD_DB, color=BAD, linestyle="--",
                 linewidth=1.2, label=THRESHOLD_LABEL)

    for position, value in zip(positions, values):
        axes.text(position, value - 1.6, f"{value:.1f}", color="white",
                  ha="center", va="top", fontsize=8.5)

    axes.set_ylim(0, max(max(values), config.STUDY_NOISE_THRESHOLD_DB) * 1.2)
    axes.set_ylabel("Mean noise level (dB)")
    axes.set_title("Average noise level by day of the week\n"
                   "weekend shaded lighter")
    axes.grid(True, axis="y", linewidth=0.4, alpha=0.4)
    axes.set_axisbelow(True)
    axes.legend(loc="upper right", framealpha=0.9)

    return save(figure, "average_by_day_of_week.png")


def main():
    with app.app_context():
        frame = load_readings()

    if frame.empty:
        print("There are no readings in the database, so there is nothing to draw.")
        print("Run this first:  python data/generate_dataset.py")
        print("             and:  python scripts/seed_db.py")
        return 1

    print(f"Read {len(frame)} reading(s) from the database.")
    print()

    for path in (draw_by_location(frame),
                 draw_by_hour(frame),
                 draw_distribution(frame),
                 draw_by_day_of_week(frame)):
        print(f"  wrote {path.relative_to(config.BASE_DIR)}")

    print()
    print("  These charts describe generated data, not measurements.")
    print()
    print("Next:  python app.py     and open /analysis")
    return 0


if __name__ == "__main__":
    sys.exit(main())