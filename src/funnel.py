"""Phase 2: run the SQL funnel queries, add medians in pandas and save the funnel figures.

Run:  python -m src.funnel
"""
from src.config import FIG_DIR, REPORTS_DIR
from src.db import query, run_sql_file
from src.plot_style import CHANNEL_COLORS, PALETTE, plt


def time_to_hire():
    """04_time_to_hire.sql plus median days (SQLite has no MEDIAN)."""
    table = run_sql_file("04_time_to_hire.sql")
    raw = query("SELECT source_channel, hired, days_to_decision FROM candidates")
    medians = raw.groupby("source_channel").days_to_decision.median().rename("median_days_to_decision")
    hired_medians = (raw[raw.hired == 1].groupby("source_channel").days_to_decision.median()
                     .rename("median_days_to_hire"))
    return table.join(medians, on="source_channel").join(hired_medians, on="source_channel")


def plot_funnel_overall(overall):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    y = range(len(overall))[::-1]                      # Applied at the top
    ax.barh(list(y), overall.candidates, color=PALETTE[0], height=0.6)
    for yi, (_, r) in zip(y, overall.iterrows()):
        step = "" if r.stage_order == 1 else f"  ·  {r.pct_from_previous:.0f}% of previous"
        ax.text(r.candidates + 40, yi, f"{r.candidates:,}{step}", va="center", fontsize=9)
    ax.set_yticks(list(y), overall.stage)
    ax.set_xlim(0, overall.candidates.max() * 1.45)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Candidates")
    ax.set_title("Hiring funnel: candidates reaching each stage")
    fig.savefig(FIG_DIR / "funnel_overall.png")
    plt.close(fig)


def plot_funnel_by_source(by_source):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for channel, color in CHANNEL_COLORS.items():
        d = by_source[by_source.source_channel == channel]
        ax.plot(d.stage, d.pct_of_applicants, marker="o", markersize=5, lw=2, color=color, label=channel)
    ax.set_yscale("log")                # later stages are tiny; log scale keeps them readable
    ax.set_yticks([2, 5, 10, 25, 50, 100], ["2%", "5%", "10%", "25%", "50%", "100%"])
    ax.set_ylabel("% of applicants reaching stage (log scale)")
    ax.set_title("Funnel by source channel")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=9)
    fig.savefig(FIG_DIR / "funnel_by_source.png")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    overall = run_sql_file("01_funnel_overall.sql")
    by_source = run_sql_file("02_funnel_by_source.sql")
    by_region = run_sql_file("03_funnel_by_region.sql")
    tth = time_to_hire()
    monthly = run_sql_file("05_monthly_trend.sql")

    for name, df in [("funnel_overall", overall), ("funnel_by_source", by_source),
                     ("funnel_by_region", by_region), ("time_to_hire", tth), ("monthly_trend", monthly)]:
        df.to_csv(REPORTS_DIR / f"{name}.csv", index=False)

    plot_funnel_overall(overall)
    plot_funnel_by_source(by_source)

    print(overall.to_string(index=False))
    print("\n", tth.to_string(index=False))
    worst = overall.dropna().sort_values("pct_from_previous").iloc[0]
    print(f"\nLeakiest step: only {worst.pct_from_previous}% of candidates move into {worst.stage}.")


if __name__ == "__main__":
    main()
