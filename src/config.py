"""Resolve the JSON settings for a specific layout, policy, and risk comparison."""

from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


@lru_cache
def defaults():
    return json.loads((ROOT / "configs/settings.json").read_text())


def case_settings(case, layout):
    sections = deepcopy(defaults())
    sections["scene"].update(
        first_seed=layout["seed"],
        lead_range=[layout["lead_x"]] * 2,
        oncoming_range=[layout["oncoming_x"][0]] * 2,
        oncoming_gaps=[[g, g] for g in layout["gaps"]],
    )
    sections["layout"] = {"sampled_layout": layout}
    sections["risk"].update(visible_weight=case.visible, hidden_weight=case.hidden)
    values = {
        k: v
        for group, fields in sections.items()
        if group != "variants"
        for k, v in fields.items()
    }
    values.setdefault("peek_rear_gap", values["follow_rear_gap"])
    values.update(sections["variants"][case.policy])
    return SimpleNamespace(
        **values, sections=sections, policy=case.policy, alpha=case.alpha
    )


def forecast_settings(c):
    return {
        key: getattr(c, key)
        for key in (
            "futures",
            "horizon",
            "dt",
            "visible_std",
            "hidden_probability",
            "hidden_speed",
        )
    }
