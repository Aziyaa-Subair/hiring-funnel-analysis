"""Phase 4: Bayesian A/B test of hire rates with a Beta-Binomial model (numpy only).

Model
-----
Each channel has an unknown hire rate p.
  Prior:      p ~ Beta(1, 1)              (flat: every rate from 0 to 1 equally plausible)
  Likelihood: hires ~ Binomial(applicants, p)
  Posterior:  p ~ Beta(1 + hires, 1 + non-hires)

We draw 100,000 samples from each channel's posterior. Comparing the samples answers
the questions a hiring manager asks directly:
  * P(A > B): how likely is it that A truly hires better than B?
  * Uplift A/B - 1: how much better, with a 95% credible interval
    ("there is a 95% probability the true uplift lies in this range").

Run:  python -m src.bayesian_ab
"""
import json

import numpy as np

from src.config import FIG_DIR, REPORTS_DIR
from src.plot_style import CHANNEL_COLORS, MUTED, plt
from src.significance import channel_counts

DRAWS = 100_000
SEED = 42
COMPARISONS = [("Referral", "Job Board"), ("LinkedIn", "Company Website")]


def posterior_samples(hires, applicants, rng, prior=(1, 1)):
    return rng.beta(prior[0] + hires, prior[1] + applicants - hires, DRAWS)


def compare(counts, a, b, seed=SEED):
    rng = np.random.default_rng(seed)
    ha, na = int(counts.loc[a, "hires"]), int(counts.loc[a, "applicants"])
    hb, nb = int(counts.loc[b, "hires"]), int(counts.loc[b, "applicants"])
    pa, pb = posterior_samples(ha, na, rng), posterior_samples(hb, nb, rng)
    uplift = pa / pb - 1
    return {
        "a": a, "b": b,
        "a_hires": ha, "a_applicants": na, "b_hires": hb, "b_applicants": nb,
        "a_mean": float(pa.mean()), "b_mean": float(pb.mean()),
        "a_ci": np.percentile(pa, [2.5, 97.5]).tolist(),
        "b_ci": np.percentile(pb, [2.5, 97.5]).tolist(),
        "prob_a_better": float((pa > pb).mean()),
        "uplift_mean": float(uplift.mean()),
        "uplift_ci": np.percentile(uplift, [2.5, 97.5]).tolist(),
        "_samples": (pa, pb, uplift),       # kept for plotting, not saved
    }


def explain(r):
    lo, hi = r["uplift_ci"]
    prob = r["prob_a_better"]
    prob_text = ">99.9%" if prob > 0.999 else "<0.1%" if prob < 0.001 else f"{prob:.1%}"
    text = (f"There is a {prob_text} probability that {r['a']} truly hires at a higher rate "
            f"than {r['b']}. Expected uplift: {r['uplift_mean']:+.0%} (95% credible interval {lo:+.0%} to {hi:+.0%}).")
    if 0.1 < r["prob_a_better"] < 0.9:
        text += " That is close to a coin flip: the data can't tell these channels apart."
    return text


def plot(r):
    pa, pb, uplift = r["_samples"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
    for name, s in [(r["a"], pa), (r["b"], pb)]:
        ax1.hist(s, bins=120, density=True, histtype="stepfilled", alpha=0.45,
                 color=CHANNEL_COLORS[name], label=f"{name} (mean {s.mean():.1%})")
        ax1.hist(s, bins=120, density=True, histtype="step", lw=1.5, color=CHANNEL_COLORS[name])
    ax1.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax1.set_xlabel("Hire rate")
    ax1.set_yticks([])
    ax1.set_title(f"Posterior hire rate: {r['a']} vs {r['b']}")
    ax1.legend(loc="upper right", fontsize=9)

    ax2.hist(uplift, bins=120, color=MUTED, alpha=0.6)
    ax2.axvline(0, color="#0b0b0b", lw=1)
    for v in r["uplift_ci"]:
        ax2.axvline(v, color=MUTED, ls="--", lw=1)
    ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:+.0%}"))
    ax2.set_yticks([])
    ax2.set_xlabel(f"Relative uplift ({r['a']} ÷ {r['b']} − 1)")
    ax2.set_title(f"P({r['a']} > {r['b']}) = {r['prob_a_better']:.1%}")
    fig.tight_layout()
    slug = f"{r['a']}_vs_{r['b']}".lower().replace(" ", "_")
    fig.savefig(FIG_DIR / f"posterior_{slug}.png")
    plt.close(fig)


FREQ_VS_BAYES = (
    "What the Bayesian view adds: the p-value answers \"if the channels were identical, how surprising "
    "would this data be?\", which is hard to act on. The posterior answers the manager's question "
    "directly: \"how likely is Referral better, and by how much?\". For LinkedIn vs Company Website, "
    "a large p-value only says \"no evidence of a difference\", while the posterior gives a ~50% chance "
    "either way and a wide credible interval for the uplift that spans zero, which shows how much "
    "uncertainty is left. The posterior can also be updated as new hires come in, using today's "
    "posterior as tomorrow's prior."
)


def run(where_sql=""):
    counts = channel_counts(where_sql)
    return [compare(counts, a, b) for a, b in COMPARISONS]


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    results = run()
    for r in results:
        plot(r)
        print(explain(r))
    print("\n" + FREQ_VS_BAYES)
    saved = [{k: v for k, v in r.items() if not k.startswith("_")} | {"conclusion": explain(r)} for r in results]
    (REPORTS_DIR / "bayesian_ab.json").write_text(
        json.dumps({"comparisons": saved, "frequentist_vs_bayesian": FREQ_VS_BAYES}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
