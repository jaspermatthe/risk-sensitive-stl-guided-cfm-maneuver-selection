"""Run a single thesis case or a deterministic partition of the full study."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
import hashlib
from importlib import import_module
from itertools import repeat
from pathlib import Path
import json
from multiprocessing import get_context

import torch
from .episode import (
    _baseline,
    _episode_ticks,
    _outcomes,
    _read_record,
    _walk,
    _write_record,
)
from .planner import Components
from .study import ROOT, Case, cases


@lru_cache
def model(module_name=None):
    parts, _ = component_set(module_name)
    torch.set_num_threads(1)
    return parts.load_generator("cpu")


@lru_cache
def source_digest():
    digest = hashlib.sha256()
    for p in sorted((ROOT / "src").glob("*.py")):
        digest.update(p.name.encode())
        digest.update(p.read_bytes())
    return digest.hexdigest()


@lru_cache
def component_set(module_name):
    """Load a user-supplied component factory once per worker."""
    if module_name is None:
        return Components(), None
    module = import_module(module_name)
    parts = module.build_components()
    if not isinstance(parts, Components):
        raise TypeError("build_components() must return src.planner.Components.")
    digest = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    return parts, {"module": module_name, "sha256": digest}


def simulate(case, output, module_name=None):
    settings = case.settings()
    folder = output / case.key
    path = folder / "episode.json.gz"
    parts, extension = component_set(module_name)
    provenance = dict(
        case=asdict(case),
        settings=settings.sections,
        torch=str(torch.__version__),
        sources=source_digest(),
        assets=json.loads((ROOT / "assets/sources.json").read_text())["files"],
    )
    if extension:
        provenance["extension"] = extension
    if path.exists():
        if _read_record(path)["provenance"] != provenance:
            raise ValueError(
                f"Settings or source changed. Choose a fresh output directory for {path}."
            )
        return path
    network, scale = model(module_name)
    # The number 1 indexes the single explicit layout inside this case.
    # Independent views of one layout share its no-robot reference trajectory.
    baseline_inputs = {
        k: settings.sections[k] for k in ("scene", "motion", "crowd", "experiment")
    }
    baseline_id = hashlib.sha256(
        json.dumps(baseline_inputs, sort_keys=True).encode()
    ).hexdigest()[:16]
    baseline = _baseline(
        output / "baselines" / str(case.scene) / source_digest() / baseline_id,
        1,
        settings,
    )
    seed, poses, people, decisions = _walk(
        network,
        scale,
        1,
        case.alpha,
        settings,
        case.policy,
        _episode_ticks(settings),
        parts,
    )
    outcomes = _outcomes(poses, people, baseline, decisions, settings)
    _write_record(
        path,
        dict(
            provenance=provenance,
            seed=seed,
            alpha=case.alpha,
            variant=case.policy,
            poses=poses,
            people=people,
            baseline=baseline[: len(poses)],
            decisions=decisions,
            outcomes=outcomes,
        ),
    )
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("one", "all"))
    parser.add_argument(
        "--layout", type=int, choices=range(1, 401), metavar="1..400", default=51
    )
    parser.add_argument(
        "--policy", choices=("guided", "no_peek", "follow_only"), default="guided"
    )
    parser.add_argument("--alpha", type=float, default=0.95)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--shard", type=int, default=0, help="Zero-based partition index."
    )
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--list",
        action="store_true",
        help="List selected cases without loading weights.",
    )
    parser.add_argument(
        "--components",
        metavar="MODULE",
        help="Import build_components() from this Python module.",
    )
    args = parser.parse_args()
    if not 0 <= args.alpha < 1 or args.workers < 1 or not 0 <= args.shard < args.shards:
        parser.error("Check the confidence, worker count, and partition index.")
    if args.scope == "one":
        case = Case(args.layout, args.policy, args.alpha)
        if args.policy == "follow_only":
            case = Case(args.layout, args.policy, args.alpha, cohort="followup")
        selected = [case]
    else:
        selected = list(cases())
    selected = selected[args.shard :: args.shards]
    if args.list:
        print("\n".join(c.key for c in selected))
        return
    if args.workers == 1:
        for case in selected:
            print(simulate(case, args.output, args.components), flush=True)
    else:
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            for path in pool.map(
                simulate, selected, repeat(args.output), repeat(args.components)
            ):
                print(path, flush=True)


if __name__ == "__main__":
    main()
