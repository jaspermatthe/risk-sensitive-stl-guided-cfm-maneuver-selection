"""Build thesis tables and paired intervals from newly generated episodes."""

from pathlib import Path
import argparse
from dataclasses import asdict

import pandas as pd
from src.episode import _read_record
from src.study import cases, layouts
from .defense import summarize_cohort
from .followup import measures, paired, METRICS


def collect(output):
    rows = []
    for case in cases():
        path = output / case.key / "episode.json.gz"
        if not path.exists():
            raise SystemExit(
                f"Missing {path}. Complete the study before building tables."
            )
        rec = _read_record(path)
        if (
            rec["provenance"]["case"] != asdict(case)
            or rec["seed"] != layouts()[str(case.scene)]["seed"]
        ):
            raise ValueError(f"Episode identity differs at {path}")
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
    return pd.DataFrame(rows)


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
    all_rows = collect(output)
    all_rows.to_csv(out / "episodes.csv", index=False)
    original = all_rows.query("cohort == 'defense'").rename(
        columns={"policy": "planner", "scene": "scene_id"}
    )
    original["contact_free"] = original.contact_free_arrival
    original["passed"] = original.recorded_merge
    summary, intervals = summarize_cohort(original)
    summary.to_csv(out / "confidence-summary.csv", index=False)
    intervals.to_csv(out / "confidence-pairs.csv", index=False)

    original = all_rows.query("cohort == 'defense'")
    follow = all_rows.query("cohort == 'followup' and policy == 'follow_only'")
    fixed = pd.concat([original.query("alpha == 0.85"), follow])
    pd.DataFrame(
        [dict(policy=k, **summarize(g)) for k, g in fixed.groupby("policy")]
    ).to_csv(out / "fixed-confidence.csv", index=False)
    modified = all_rows.query(
        "cohort == 'followup' and (visible != 20 or hidden != 19.5)"
    )
    subset = set(modified.scene)
    if len(subset) != 64:
        raise ValueError("Expected the frozen 64-layout subset.")
    reference = original[
        original.scene.isin(subset) & original.alpha.isin([0.85, 0.95])
    ]
    columns = ["policy", "alpha", "visible", "hidden"]
    conditions = []
    effects = []
    for values, group in pd.concat([reference, modified]).groupby(columns):
        keys = dict(zip(columns, values))
        conditions.append(dict(**keys, **summarize(group)))
        if values[2:] == (20, 19.5):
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
