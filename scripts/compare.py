"""Compare the executed trajectory, maneuver choices, and outcomes of two episodes."""

import argparse
import gzip
import json
from pathlib import Path


def read(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def compare(actual, thesis):
    for key in ("seed", "variant", "alpha"):
        if actual[key] != thesis[key]:
            raise ValueError(f"Different {key}: {actual[key]} and {thesis[key]}")
    left = [(d["mode"], d["selected"]) for d in actual["decisions"]]
    right = [(d["mode"], d["selected"]) for d in thesis["decisions"]]
    first = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), None)
    if first is None and len(left) != len(right):
        first = min(len(left), len(right))
    poses = list(zip(actual["poses"], thesis["poses"]))
    first_pose = next((i for i, (a, b) in enumerate(poses) if a != b), None)
    if first_pose is None and len(actual["poses"]) != len(thesis["poses"]):
        first_pose = len(poses)
    import math

    offsets = [math.dist(a[:2], b[:2]) for a, b in poses]
    outcomes = {
        key: {"rerun": actual["outcomes"].get(key), "thesis": value}
        for key, value in thesis["outcomes"].items()
        if actual["outcomes"].get(key) != value
    }
    return dict(
        seed=actual["seed"],
        policy=actual["variant"],
        alpha=actual["alpha"],
        rerun_ticks=len(left),
        thesis_ticks=len(right),
        first_different_decision=first,
        first_different_pose=first_pose,
        max_xy_difference_m=max(offsets),
        outcome_differences=outcomes,
        exact_match=left == right
        and actual["poses"] == thesis["poses"]
        and actual["outcomes"] == thesis["outcomes"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rerun", type=Path)
    parser.add_argument("thesis", type=Path)
    args = parser.parse_args()
    report = compare(read(args.rerun), read(args.thesis))
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["exact_match"] else 1)
