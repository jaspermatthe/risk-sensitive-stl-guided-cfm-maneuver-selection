"""Compare maneuver policies and clearance risk on the same pedestrian encounters.

Each layout fixes the starting positions, gap pattern, and random seed.
Reusing it across policies and confidence levels pairs their outcomes by layout.
The risk-weight experiments use 64 of these layouts. Repeat selected default
cases separately to check reproducibility without counting them twice.
"""

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import json
from .config import ROOT, case_settings, defaults

ALPHAS = tuple(defaults()["experiment"]["alphas"])
VISIBLE_WEIGHT = defaults()["risk"]["visible_weight"]
HIDDEN_WEIGHT = defaults()["risk"]["hidden_weight"]
SINGLE_TERM_WEIGHTS = ((VISIBLE_WEIGHT, 0.0), (0.0, HIDDEN_WEIGHT))
WEIGHT_SWEEP = (
    (VISIBLE_WEIGHT / 2, HIDDEN_WEIGHT),
    (VISIBLE_WEIGHT * 2, HIDDEN_WEIGHT),
    (VISIBLE_WEIGHT, HIDDEN_WEIGHT / 2),
    (VISIBLE_WEIGHT, HIDDEN_WEIGHT * 2),
)


@lru_cache
def layouts():
    return json.loads((ROOT / "configs/layouts.json").read_text())


@dataclass(frozen=True)
class Case:
    scene: int
    policy: str
    alpha: float
    visible: float = VISIBLE_WEIGHT
    hidden: float = HIDDEN_WEIGHT
    replay: bool = False

    @property
    def key(self):
        folder = "replays" if self.replay else "episodes"
        return f"{folder}/{self.scene:03d}/{self.policy}/a{self.alpha:g}-v{self.visible:g}-h{self.hidden:g}"

    def record_path(self, output):
        """Read a case from the current layout or the first release's directory layout."""
        path = output / self.key / "episode.json.gz"
        if path.exists():
            return path
        legacy = (
            "followup"
            if self.replay
            or self.policy == "follow_only"
            or (self.visible, self.hidden) != (20.0, 19.5)
            else "defense"
        )
        older = (
            output
            / legacy
            / Path(self.key).relative_to(Path(self.key).parts[0])
            / "episode.json.gz"
        )
        return older if older.is_file() else path

    def settings(self):
        return case_settings(self, layouts()[str(self.scene)])


def cases():
    for scene in sorted(map(int, layouts())):
        for policy in ("guided", "no_peek"):
            for alpha in ALPHAS:
                yield Case(scene, policy, alpha)
        yield Case(scene, "follow_only", 0.85)

    with (ROOT / "configs/risk_layouts.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            scene = int(row["layout"])
            for alpha in (0.85, 0.95):
                for visible, hidden in SINGLE_TERM_WEIGHTS:
                    yield Case(scene, "guided", alpha, visible, hidden)
                if int(row["repeat_controls"]):
                    for policy in ("guided", "no_peek"):
                        yield Case(scene, policy, alpha, replay=True)
            for policy in ("guided", "no_peek"):
                for visible, hidden in WEIGHT_SWEEP:
                    yield Case(scene, policy, 0.85, visible, hidden)
