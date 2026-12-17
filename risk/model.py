"""Portable model format. One logistic regression and its decision threshold."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from risk.data import FEATURES, split


def probability(model, x):
    if model["features"] != FEATURES:
        raise ValueError("Feature order changed")
    z = (np.asarray(x) - model["mean"]) / model["scale"]
    score = z @ model["weights"] + model["bias"]
    return 1 / (1 + np.exp(-np.clip(score, -60, 60)))


def report(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "missed": int(fn),
        "unnecessary_reviews": int(fp),
        "correct_reviews": int(tp),
        "correct_passes": int(tn),
        "cost": int(5 * fn + fp),
    }


def train(x, y):
    (xt, yt), (xv, yv), (xs, ys) = split(x, y)
    scaler = StandardScaler().fit(xt)
    clf = LogisticRegression(max_iter=500).fit(scaler.transform(xt), yt)
    model = {
        "features": FEATURES,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "weights": clf.coef_[0].tolist(),
        "bias": float(clf.intercept_[0]),
    }
    # The JSON predictor must agree with scikit-learn before we trust the export.
    probs = probability(model, xv)
    np.testing.assert_allclose(
        probs, clf.predict_proba(scaler.transform(xv))[:, 1], atol=1e-10
    )
    sweep = [
        dict(threshold=t, **report(yv, probs >= t))
        for t in (0.10, 0.15, 0.20, 0.25, 0.35, 0.50)
    ]
    best = min(sweep, key=lambda r: (r["cost"], -r["recall"]))
    model["threshold"] = best["threshold"]
    # Evaluate the selected policy on the held-out tail once.
    candidate = report(ys, probability(model, xs) >= model["threshold"])
    baseline = report(ys, xs[:, 1] >= 1)
    return model, {"candidate": candidate, "baseline": baseline, "validation": sweep}


def acceptable(results):
    candidate = results["candidate"]
    return (
        candidate["recall"] >= 0.60 and candidate["cost"] < results["baseline"]["cost"]
    )
