"""Define the matched layouts and the two published cohorts."""

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import json
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
ALPHAS = (0.0, 0.25, 0.5, 0.75, 0.8, 0.85, 0.875, 0.9, 0.925, 0.95)


@lru_cache
def layouts():
    return json.loads((ROOT / "configs/layouts.json").read_text())


@dataclass(frozen=True)
class Case:
    scene: int
    policy: str
    alpha: float
    visible: float = 20.0
    hidden: float = 19.5
    cohort: str = "defense"

    @property
    def key(self):
        return f"{self.cohort}/{self.scene:03d}/{self.policy}/a{self.alpha:g}-v{self.visible:g}-h{self.hidden:g}"

    def settings(self):
        sections = json.loads((ROOT / "configs/settings.json").read_text())
        layout = layouts()[str(self.scene)]
        sections["scene"].update(
            first_seed=layout["seed"],
            lead_range=[layout["lead_x"]] * 2,
            oncoming_range=[layout["oncoming_x"][0]] * 2,
            oncoming_gaps=[[g, g] for g in layout["gaps"]],
        )
        sections["confidence"]["sampled_layout"] = layout
        sections["risk"].update(visible_weight=self.visible, hidden_weight=self.hidden)
        variants = dict(sections["variants"], follow_only={"peek_enabled": False})
        values = {
            k: v
            for group, fields in sections.items()
            if group != "variants"
            for k, v in fields.items()
        }
        values.setdefault("peek_rear_gap", values["follow_rear_gap"])
        return SimpleNamespace(**values, sections=sections, variants=variants)


def cases():
    for scene in sorted(map(int, layouts())):
        for policy in ("guided", "no_peek"):
            for alpha in ALPHAS:
                yield Case(scene, policy, alpha)
    with (ROOT / "configs/followup.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            yield Case(
                int(row["scene_id"]),
                row["planner"],
                float(row["alpha"]),
                float(row["visible_weight"]),
                float(row["hidden_weight"]),
                "followup",
            )
