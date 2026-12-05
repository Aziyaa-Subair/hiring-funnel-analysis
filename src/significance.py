"""Phase 3: frequentist significance tests on hire rate by source channel.

1. Chi-square test of independence: source_channel x hired (are hire rates equal?)
2. Two-proportion z-tests for the two planned comparisons:
      Referral vs Job Board, LinkedIn vs Company Website
3. All 10 channel pairs with a Bonferroni correction (the multiple-comparisons problem)

Run:  python -m src.significance
"""
import itertools
import json

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest

from src.config import ALPHA, REPORTS_DIR
from src.db import query

PLANNED_PAIRS = [("Referral", "Job Board"), ("LinkedIn", "Company Website")]


def channel_counts(where_sql=""):
    """Applicants and hires per channel. `where_sql` (using alias c) lets the dashboard filter."""
    return query(f"""
        SELECT source_channel, COUNT(*) AS applicants, SUM(hired) AS hires
        FROM candidates c {where_sql}
        GROUP BY source_channel ORDER BY source_channel
    """).set_index("source_channel")


def chi_square_test(counts):
    """Chi-square test of independence on the channel x (hired, not hired) table."""
    table = np.column_stack([counts.hires, counts.applicants - counts.hires])
    chi2, p, dof, expected = stats.chi2_contingency(table)
    n = table.sum()
    cramers_v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))   # 0 = no association, 1 = perfect
    return {"chi2": float(chi2), "p_value": float(p), "dof": int(dof), "cramers_v": float(cramers_v),
            "min_expected": float(expected.min()), "n": int(n)}


def two_proportion_test(counts, a, b):
    """z-test for hire rate of channel a vs channel b, with a 95% CI for the difference."""
    x = np.array([counts.loc[a, "hires"], counts.loc[b, "hires"]])
    n = np.array([counts.loc[a, "applicants"], counts.loc[b, "applicants"]])
    z, p = proportions_ztest(x, n)
    pa, pb = x / n
    diff = pa - pb
    se = np.sqrt(pa * (1 - pa) / n[0] + pb * (1 - pb) / n[1])    # unpooled SE for the CI
    return {"a": a, "b": b, "rate_a": float(pa), "rate_b": float(pb), "diff": float(diff),
            "ci_low": float(diff - 1.96 * se), "ci_high": float(diff + 1.96 * se),
            "ratio": float(pa / pb), "z": float(z), "p_value": float(p)}


def all_pairs_bonferroni(counts):
    """Test every pair of channels and apply a Bonferroni correction.

    With 10 comparisons at alpha = 0.05 we'd expect ~0.5 false positives by chance alone,
    so each p-value is multiplied by the number of tests (capped at 1).
    """
    pairs = list(itertools.combinations(counts.index, 2))
    rows = [two_proportion_test(counts, a, b) for a, b in pairs]
    df = pd.DataFrame(rows)
    df["p_bonferroni"] = (df.p_value * len(pairs)).clip(upper=1.0)
    df["significant_after_correction"] = df.p_bonferroni < ALPHA
    return df.sort_values("p_value").reset_index(drop=True)


def explain_chi(res):
    verdict = ("hire rate depends on source channel" if res["p_value"] < ALPHA
               else "we can't rule out that all channels hire at the same rate")
    v = res["cramers_v"]
    size = "negligible" if v < 0.1 else "small" if v < 0.3 else "medium" if v < 0.5 else "large"
    return (f"Chi-square test: χ²({res['dof']}) = {res['chi2']:.1f}, p = {res['p_value']:.4f}, "
            f"Cramér's V = {v:.3f}. So {verdict}. The effect size is {size}: significant does not "
            f"mean big, and channel explains only a little of who gets hired.")


def explain_pair(r):
    if r["p_value"] < 0.001:
        p_text = "p < 0.001"
    else:
        p_text = f"p = {r['p_value']:.3f}"
    head = (f"{r['a']} hires at {r['rate_a']:.1%} vs {r['b']} at {r['rate_b']:.1%} "
            f"(difference {r['diff'] * 100:+.1f} percentage points, 95% CI {r['ci_low'] * 100:+.1f} to {r['ci_high'] * 100:+.1f}; {p_text}). ")
    if r["p_value"] < ALPHA:
        return head + "This gap is unlikely to be chance."
    return head + ("Not significant: the CI includes zero, so the data are consistent with no difference. "
                   "That is not proof the channels are equal; it means any gap is too small to detect here.")


def run(where_sql=""):
    counts = channel_counts(where_sql)
    chi = chi_square_test(counts)
    planned = [two_proportion_test(counts, a, b) for a, b in PLANNED_PAIRS]
    pairs = all_pairs_bonferroni(counts)
    return {
        "chi_square": chi,
        "planned": planned,
        "all_pairs": pairs,
        "conclusions": [explain_chi(chi)] + [explain_pair(r) for r in planned],
    }


def main():
    res = run()
    res["all_pairs"].to_csv(REPORTS_DIR / "pairwise_bonferroni.csv", index=False)
    out = {k: v for k, v in res.items() if k != "all_pairs"}
    (REPORTS_DIR / "significance.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n\n".join(res["conclusions"]))
    print("\nAll pairs (Bonferroni-corrected):")
    cols = ["a", "b", "rate_a", "rate_b", "p_value", "p_bonferroni", "significant_after_correction"]
    print(res["all_pairs"][cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
