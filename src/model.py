"""Phase 7 (optional): logistic regression for P(hired).

    hired ~ assessment_score + source_channel + role_family

Fitted on candidates who reached the Assessment stage, because assessment_score only
exists for them (it is NULL for everyone else).

Why gender is EXCLUDED from the features: a hiring model must not use a protected
characteristic directly. But leaving it out is not enough. If another feature is
correlated with gender (a "proxy"), the model can still treat groups differently.
Here the assessment score is a proxy, because the assessment itself is biased
(planted effect), so we check whether predictions differ by gender anyway.

Run:  python -m src.model
"""
import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from src.config import REPORTS_DIR
from src.db import query

SEED = 42
FORMULA = "hired ~ assessment_score + C(source_channel, Treatment('Job Board')) + C(role_family)"


def roc_auc(y_true, y_score):
    """ROC-AUC = probability a random hire scores higher than a random non-hire (Mann-Whitney U)."""
    y_true = np.asarray(y_true)
    ranks = stats.rankdata(y_score)
    n_pos, n_neg = y_true.sum(), len(y_true) - y_true.sum()
    return (ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def run():
    df = query("SELECT * FROM candidates WHERE assessment_score IS NOT NULL")
    rng = np.random.default_rng(SEED)
    test_mask = rng.random(len(df)) < 0.3            # 70/30 train/test split
    train, test = df[~test_mask], df[test_mask]

    model = smf.logit(FORMULA, data=train).fit(disp=False)
    test_auc = roc_auc(test.hired, model.predict(test))

    coefs = pd.DataFrame({"coef": model.params, "odds_ratio": np.exp(model.params),
                          "p_value": model.pvalues}).round(4)

    # Fairness check: gender was not a feature, but do predictions still differ by gender?
    df["predicted"] = model.predict(df)
    by_gender = df.groupby("gender").agg(n=("hired", "size"), actual_hire_rate=("hired", "mean"),
                                         mean_predicted=("predicted", "mean"),
                                         mean_assessment_score=("assessment_score", "mean")).round(4)
    return model, coefs, test_auc, by_gender


def main():
    model, coefs, auc, by_gender = run()
    coefs.to_csv(REPORTS_DIR / "model_coefficients.csv")
    by_gender.to_csv(REPORTS_DIR / "model_predictions_by_gender.csv")
    (REPORTS_DIR / "model_metrics.json").write_text(
        json.dumps({"test_roc_auc": auc, "n_train": int(model.nobs), "formula": FORMULA}, indent=2),
        encoding="utf-8")
    print(f"Test ROC-AUC: {auc:.3f}  (0.5 = coin flip, 1.0 = perfect)\n")
    print(coefs.to_string())
    print("\nPredictions by gender (gender NOT in the model):")
    print(by_gender.to_string())


if __name__ == "__main__":
    main()
