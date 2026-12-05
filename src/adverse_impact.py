"""Phase 5: adverse impact check with the four-fifths (80%) rule.

For every stage transition and every group (gender, region):
    selection rate = passed / entered
    impact ratio   = group's rate / highest group's rate
A ratio below 0.80 is FLAGGED (US Uniform Guidelines, 29 CFR 1607.4D).

The four-fifths rule is a rule of thumb, not a statistical test. Small groups give
noisy ratios, so every flagged cell also gets Fisher's exact test against the
reference group. A flag means "investigate this stage", not "proof of bias".

Run:  python -m src.adverse_impact
"""
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy import stats

from src.config import ALPHA, FIG_DIR, FOUR_FIFTHS, MIN_GROUP_N, REPORTS_DIR, SQL_DIR
from src.db import query
from src.plot_style import plt

ADVERSE = "Adverse impact"            # ratio < 0.8 AND the gap is statistically significant
NOISE = "Flag: not significant"       # ratio < 0.8 but could be chance
SMALL = "Small sample"                # too few candidates to judge
OK = "Pass"
REF = "Reference"
NO_PASSES = "No one passed"           # impact ratio undefined
COLUMNS = ["dimension", "transition", "from_order", "group", "entered", "passed", "selection_rate",
           "reference_group", "impact_ratio", "flagged", "fisher_p", "status"]


def selection_table(where_sql=""):
    sql = (SQL_DIR / "06_selection_by_group.sql").read_text(encoding="utf-8").replace("{where}", where_sql)
    return query(sql)


def four_fifths(sel):
    rows = []
    for (dim, transition), g in sel.groupby(["dimension", "transition"], sort=False):
        g = g[g.entered > 0].copy()
        if g.empty:            # nobody reached this stage (possible with narrow dashboard filters)
            continue
        g["rate"] = g.passed / g.entered
        # Reference = highest rate among groups big enough to trust (so a group of 5 can't set the bar)
        big = g[g.entered >= MIN_GROUP_N]
        ref = (big if len(big) else g).sort_values("rate").iloc[-1]
        for _, r in g.iterrows():
            ratio = r.rate / ref.rate if ref.rate > 0 else np.nan
            p = np.nan
            if np.isnan(ratio):   # nobody in any group passed, so there is nothing to compare
                status = NO_PASSES
            elif r.group == ref.group:
                status = REF
            elif r.entered < MIN_GROUP_N:
                status = SMALL
            elif ratio < FOUR_FIFTHS:
                # Fisher's exact test on the 2x2 table: (this group vs reference) x (passed vs failed)
                table = [[r.passed, r.entered - r.passed], [ref.passed, ref.entered - ref.passed]]
                p = stats.fisher_exact(table)[1]
                status = ADVERSE if p < ALPHA else NOISE
            else:
                status = OK
            rows.append({"dimension": dim, "transition": transition, "from_order": r.from_order,
                         "group": r.group, "entered": int(r.entered), "passed": int(r.passed),
                         "selection_rate": r.rate, "reference_group": ref.group,
                         "impact_ratio": ratio, "flagged": bool(ratio < FOUR_FIFTHS and status != SMALL),
                         "fisher_p": p, "status": status})
    return pd.DataFrame(rows, columns=COLUMNS).sort_values(["dimension", "from_order", "group"]).reset_index(drop=True)


# Diverging colour scale centred on the 0.80 threshold: red = below, blue = above.
CMAP = LinearSegmentedColormap.from_list("impact", ["#d03b3b", "#f0efec", "#2a78d6"])


def plot_heatmap(res, path=None):
    res = res.assign(row=res.dimension.str.title() + ": " + res.group)
    grid = res.pivot(index="row", columns="transition", values="impact_ratio")
    grid = grid[res.sort_values("from_order").transition.unique()]
    status = res.pivot(index="row", columns="transition", values="status").loc[grid.index, grid.columns]

    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.imshow(grid.values, cmap=CMAP, norm=TwoSlopeNorm(vmin=0.6, vcenter=FOUR_FIFTHS, vmax=1.1), aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            s = status.iat[i, j]
            mark = {ADVERSE: "  ✖", NOISE: "  ?", SMALL: "  n<30"}.get(s, "")
            weight = "bold" if s == ADVERSE else "normal"
            ax.text(j, i, f"{grid.iat[i, j]:.2f}{mark}", ha="center", va="center", fontsize=9, weight=weight)
    ax.set_xticks(range(grid.shape[1]), grid.columns, rotation=20, ha="right")
    ax.set_yticks(range(grid.shape[0]), grid.index)
    ax.grid(False)
    ax.set_title("Impact ratio by stage (four-fifths rule: red < 0.80; ✖ = significant adverse impact)")
    fig.tight_layout()
    if path:
        fig.savefig(path)
        plt.close(fig)
    return fig


def main():
    res = four_fifths(selection_table())
    res.to_csv(REPORTS_DIR / "adverse_impact.csv", index=False)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_heatmap(res, FIG_DIR / "impact_ratio_heatmap.png")
    flagged = res[res.flagged]
    cols = ["dimension", "transition", "group", "selection_rate", "reference_group", "impact_ratio",
            "fisher_p", "status"]
    print("Flagged cells (impact ratio < 0.80):")
    print(flagged[cols].round(4).to_string(index=False) if len(flagged) else "none")


if __name__ == "__main__":
    main()
