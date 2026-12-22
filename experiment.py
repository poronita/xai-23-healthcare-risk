"""Known ground truth, so the explanation can be marked right or wrong."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

SEED = 79
TRUE_EFFECT = {"age": 1.0, "systolic_bp": 0.7, "smoker": 0.9, "bmi": 0.4,
               "shoe_size": 0.0, "birth_month": 0.0}


def make_data(n=5000, seed=SEED):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"age": rng.uniform(30, 80, n), "systolic_bp": rng.normal(128, 15, n),
                      "smoker": rng.integers(0, 2, n), "bmi": rng.normal(27, 4, n),
                      "shoe_size": rng.normal(41, 2, n), "birth_month": rng.integers(1, 13, n)})
    Z = (X - X.mean()) / X.std()
    logit = sum(w * Z[c] for c, w in TRUE_EFFECT.items()) - 1.2
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, y


def run():
    X, y = make_data()
    Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=SEED)
    model = GradientBoostingClassifier(max_depth=2, random_state=SEED).fit(Xtr, ytr)
    imp = permutation_importance(model, Xte, yte, n_repeats=20, random_state=SEED,
                                 scoring="neg_brier_score").importances_mean
    table = pd.DataFrame({"feature": X.columns, "built_in_effect": [TRUE_EFFECT[c] for c in X.columns],
                          "permutation_importance": imp}).sort_values("permutation_importance", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(table.built_in_effect, table.permutation_importance, color="#1f5fa8")
    for _, r in table.iterrows():
        ax.annotate(r.feature, (r.built_in_effect, r.permutation_importance), fontsize=8)
    ax.set_xlabel("true effect used to make the data")
    ax.set_ylabel("what the explanation says")
    return table, fig


if __name__ == "__main__":
    from report import save

    save(*run())
