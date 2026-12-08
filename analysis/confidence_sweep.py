"""Summarize the two passing policies with a paired bootstrap, ordered by confidence and metric."""

import numpy as np
import pandas as pd

POLICIES = {
    "no_peek": ("Follow–Pass", "#1f77b4", "o"),
    "guided": ("Follow–Peek–Pass", "#ff7f0e", "s"),
}
METRICS = {
    "contact_free": "Contact-free completion (%)",
    "time_s": "Time to goal (s)",
    "min_clearance_m": "Minimum swept clearance (cm)",
    "deviation_m": "Pedestrian deviation (cm)",
    "passed": "Completed pass (%)",
}


def summarize_confidence_sweep(runs):
    summary, effects = [], []
    rng = np.random.default_rng(62110)
    for alpha, group in runs.groupby("alpha"):
        for metric in METRICS:
            binary = metric in ("contact_free", "passed")
            scale = 1 if metric == "time_s" else 100
            wide = (
                group.pivot(index="scene_id", columns="planner", values=metric).astype(
                    float
                )
                * scale
            )
            indices = rng.integers(0, len(wide), size=(4000, len(wide)))
            stats = np.nanmean if binary else np.nanmedian
            draws = {}
            for policy in POLICIES:
                a = wide[policy].to_numpy()
                q1, q3 = np.nanquantile(a, [0.25, 0.75])
                summary.append(
                    dict(
                        alpha=alpha,
                        planner=policy,
                        metric=metric,
                        n=int(np.isfinite(a).sum()),
                        value=stats(a),
                        q1=q1,
                        q3=q3,
                    )
                )
                draws[policy] = stats(a[indices], axis=1)
            diff = draws["guided"] - draws["no_peek"]
            lower, upper = np.quantile(diff, [0.025, 0.975])
            effects.append(
                dict(
                    alpha=alpha,
                    metric=metric,
                    difference=stats(wide.guided) - stats(wide.no_peek),
                    lower=lower,
                    upper=upper,
                )
            )
    return pd.DataFrame(summary), pd.DataFrame(effects)
