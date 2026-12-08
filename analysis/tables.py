"""Build thesis tables and paired intervals from newly generated episodes."""

from pathlib import Path
import argparse
from dataclasses import asdict, replace
from scripts.compare import compare

import pandas as pd
from src.episode import _read_record
from src.study import cases, layouts, VISIBLE_WEIGHT, HIDDEN_WEIGHT
from .confidence_sweep import summarize_confidence_sweep
from .paired_outcomes import measures, paired, METRICS


def collect(output):
    rows = []
    replays = []
    for case in cases():
        path = case.record_path(output)
        if not path.exists():
            raise SystemExit(
                f"Missing {path}. Complete the study before building tables."
            )
        rec = _read_record(path)
        identity = dict(rec["provenance"]["case"])
        if "cohort" in identity:
            group = identity.pop("cohort")
            identity["replay"] = (
                group == "followup"
                and case.policy != "follow_only"
                and (case.visible, case.hidden) == (20.0, 19.5)
            )
        if (
            identity != asdict(case)
            or rec["seed"] != layouts()[str(case.scene)]["seed"]
        ):
            raise ValueError(f"Episode identity differs at {path}")
        if case.replay:
            reference = _read_record(replace(case, replay=False).record_path(output))
            comparison = compare(rec, reference)
            replays.append(
                dict(
                    layout=case.scene,
                    policy=case.policy,
                    alpha=case.alpha,
                    exact_match=comparison["exact_match"],
                    first_different_decision=comparison["first_different_decision"],
                    max_xy_difference_m=comparison["max_xy_difference_m"],
                )
            )
        first_pass = next(
            (d["tick"] for d in rec["decisions"] if d["mode"] == "pass"), None
        )
        dt = rec["provenance"]["settings"]["motion"]["dt"]
        rows.append(
            dict(
                **asdict(case),
                **measures(rec),
                layout_seed=rec["seed"],
                pattern=layouts()[str(case.scene)]["pattern"],
                first_pass_s=None if first_pass is None else dt * first_pass,
            )
        )
    return pd.DataFrame(rows), pd.DataFrame(replays)


def summarize(group):
    return dict(
        layouts=len(group),
        arrivals=group.arrived.sum(),
        contact_free=group.contact_free_arrival.sum(),
        wall_contacts=group.wall_contact.sum(),
        pass_initiations=group.pass_selected.sum(),
        overtakes=group.overtook_lead.sum(),
        merges=group.recorded_merge.sum(),
        first_pass_s=group.first_pass_s.dropna().median(),
        time_s=group.time_s.median(),
        clearance_cm=100 * group.min_clearance_m.median(),
        deviation_cm=100 * group.deviation_m.median(),
    )


def by_layout(frame):
    # Preserve undefined measurements so both members of each pair determine eligibility.
    return {
        r["scene"]: {k: None if pd.isna(v) else v for k, v in r.items()}
        for r in frame.to_dict("records")
    }


def tables(output):
    out = output / "tables"
    out.mkdir(parents=True, exist_ok=True)
    all_rows, replays = collect(output)
    replays.to_csv(out / "replay-checks.csv", index=False)
    all_rows.to_csv(out / "episodes.csv", index=False)
    study = all_rows.loc[~all_rows.replay]
    standard_weights = (study.visible == VISIBLE_WEIGHT) & (
        study.hidden == HIDDEN_WEIGHT
    )
    baseline = study.loc[standard_weights]
    passing = baseline.query("policy != 'follow_only'")
    sweep = passing.rename(columns={"policy": "planner", "scene": "scene_id"})
    sweep["contact_free"] = sweep.contact_free_arrival
    sweep["passed"] = sweep.recorded_merge
    summary, intervals = summarize_confidence_sweep(sweep)
    summary.to_csv(out / "confidence-summary.csv", index=False)
    intervals.to_csv(out / "confidence-pairs.csv", index=False)

    fixed = baseline.query("alpha == 0.85")
    pd.DataFrame(
        [dict(policy=k, **summarize(g)) for k, g in fixed.groupby("policy")]
    ).to_csv(out / "fixed-confidence.csv", index=False)
    modified = study.loc[~standard_weights]
    subset = set(modified.scene)
    if len(subset) != 64:
        raise ValueError("Expected the frozen 64-layout subset.")
    reference = passing[passing.scene.isin(subset) & passing.alpha.isin([0.85, 0.95])]
    columns = ["policy", "alpha", "visible", "hidden"]
    conditions = []
    effects = []
    for values, group in pd.concat([reference, modified]).groupby(columns):
        keys = dict(zip(columns, values))
        conditions.append(dict(**keys, **summarize(group)))
        if values[2:] == (VISIBLE_WEIGHT, HIDDEN_WEIGHT):
            continue
        other = reference[
            (reference.policy == values[0]) & (reference.alpha == values[1])
        ]
        before, after = by_layout(other), by_layout(group)
        for metric in METRICS:
            effects.append(dict(**keys, **paired(after, before, subset, metric)))
    pd.DataFrame(conditions).to_csv(out / "risk-conditions.csv", index=False)
    pd.DataFrame(effects).to_csv(out / "risk-effects.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    tables(parser.parse_args().output)
