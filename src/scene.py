"""Frozen CFM and observed hallway. Positions are metres and time is seconds."""

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np
import rvo2
import torch


def load_cfm(device="auto"):
    """Load the frozen velocity model and its physical scale (Mizuta & Leung, 2026)."""
    root = Path(__file__).resolve().parents[1] / "assets"
    manifest = json.loads((root / "sources.json").read_text())
    for name, source in manifest["files"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"Check the SHA-256 digest for {name}.")
    args = json.loads((root / "args.json").read_text())
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(
            root / "checkpoint.pth", weights_only=True, map_location="cpu"
        )
    if vars(checkpoint["args"]) != args:
        raise ValueError("The checkpoint and model arguments differ.")
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    from assets.upstream.transformer import TransformerModel

    model = TransformerModel()
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval().requires_grad_(False).to(device), float(args["scale"])


def stream_seed(layout_seed, stream, tick=0):
    """Derive an independent repeatable seed. Alpha never enters the seed."""
    key = f"{layout_seed}/{stream}/{tick}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little")


def starting_positions(layout, c):
    """Return the lead and oncoming xy centres in metres and the matched layout seed."""
    seed = c.first_seed + layout - 1
    rng = np.random.default_rng(seed)
    lead = rng.uniform(*c.lead_range)
    first = rng.uniform(*c.oncoming_range)
    oncoming = np.cumsum([first, *(rng.uniform(*bounds) for bounds in c.oncoming_gaps)])
    return np.column_stack(
        ([lead, *oncoming], [c.home_y] + [c.oncoming_y] * len(oncoming))
    ), seed


def swept_distance(relative):
    """Return the distance to the origin along each relative xy segment."""
    if relative.shape[-2] == 1:
        return np.linalg.norm(relative, axis=-1)
    start = relative[..., :-1, :]
    delta = np.diff(relative, axis=-2)
    length_squared = np.sum(delta**2, axis=-1)
    projection = -np.sum(start * delta, axis=-1)
    # A stationary relative segment has the same distance at every point.
    fraction = np.divide(
        projection,
        length_squared,
        out=np.zeros_like(length_squared),
        where=length_squared > 0,
    ).clip(0.0, 1.0)
    return np.linalg.norm(start + fraction[..., None] * delta, axis=-1)


class Crowd:
    """ORCA walkers with fluctuating preferred speed (van den Berg et al., 2011; Corbetta et al., 2018)."""

    def __init__(self, positions, seed, c):
        self.xy = np.array(positions, dtype=float, copy=True).reshape(-1, 2)
        self.lanes = np.where(np.arange(len(self.xy)) == 0, c.home_y, c.oncoming_y)
        self.direction = np.where(np.arange(len(self.xy)) == 0, 1, -1)
        self.velocity = np.column_stack(
            (self.direction * c.pace_mean, np.zeros(len(self.xy)))
        )
        self.offset = np.zeros(len(self.xy))
        self.rng = np.random.default_rng(stream_seed(seed, "pace"))
        self.c = c

    def _orca_velocities(self, preferred, robot_pose, robot_velocity):
        c = self.c
        sim = rvo2.PyRVOSimulator(
            c.dt,
            c.neighbor_distance,
            len(self.xy),
            c.orca_horizon,
            c.orca_horizon,
            c.ped_radius,
            c.ped_cap,
        )
        for y in [-c.width / 2, c.width / 2]:
            sim.addObstacle([(-1000.0, y), (c.length + 1000.0, y)])
        sim.processObstacles()
        for xy, velocity, target in zip(self.xy, self.velocity, preferred):
            i = sim.addAgent(tuple(xy))
            sim.setAgentVelocity(i, tuple(velocity))
            sim.setAgentPrefVelocity(i, tuple(target))
        if robot_pose is not None:
            i = sim.addAgent(tuple(robot_pose[:2]))
            sim.setAgentRadius(i, c.robot_radius)
            sim.setAgentMaxSpeed(i, c.speed_limit)
            sim.setAgentVelocity(i, tuple(robot_velocity))
            sim.setAgentPrefVelocity(i, tuple(robot_velocity))
        sim.doStep()
        return np.array([sim.getAgentVelocity(i) for i in range(len(self.xy))]).reshape(
            -1, 2
        )

    def step(self, robot_pose=None, robot_velocity=None, *, measure_response=False):
        """Advance one tick. Supply the robot's start pose (3,) and executed xy velocity (2,) in m/s."""
        if (robot_pose is None) != (robot_velocity is None):
            raise ValueError(
                "Supply both robot pose and step velocity for an encounter."
            )
        c = self.c
        pace = np.clip(c.pace_mean + self.offset, *c.pace_bounds)
        preferred = np.column_stack(
            (self.direction * pace, c.route_gain * (self.lanes - self.xy[:, 1]))
        )
        velocity = self._orca_velocities(preferred, robot_pose, robot_velocity)
        self.ego_response = np.zeros(len(self.xy), dtype=bool)
        lead_avoids_robot = getattr(c, "lead_avoids_robot", True)
        if robot_pose is not None and (measure_response or not lead_avoids_robot):
            without_ego = self._orca_velocities(preferred, None, None)
            if not lead_avoids_robot:
                # The lead still avoids other walkers. Ignore only the robot in its solve.
                velocity[:1] = without_ego[:1]
            if measure_response:
                self.ego_response = (
                    np.linalg.norm(velocity - without_ego, axis=1) > c.orca_response_tol
                )
        self.velocity = velocity
        self.xy += c.dt * self.velocity
        decay = np.exp(-c.dt / c.pace_time)
        self.offset = decay * self.offset + c.pace_std * np.sqrt(
            1 - decay**2
        ) * self.rng.normal(size=len(pace))
        return self.xy.copy()


def occluded(eye, targets, blockers, radius):
    """Return a Boolean per target. Check the open sight segment against walker discs."""
    ray = targets - eye
    length2 = np.maximum((ray * ray).sum(axis=1), 1e-12)
    shadow = np.zeros(len(targets), dtype=bool)
    for xy in blockers:
        fraction = (ray @ (xy - eye)) / length2
        nearest = eye + fraction[:, None] * ray
        shadow |= (
            (fraction > 0)
            & (fraction < 1 - 1e-8)
            & (np.linalg.norm(nearest - xy, axis=1) < radius)
        )
    return shadow


def observe(pose, people, history, c):
    """Update continuous observation history. Return visible IDs, xy, xy velocity and hidden lane sites.

    Sharma & How (2024), §IV, motivates occlusion. Arrays have shapes (P,), (P,2),
    (P,2), (S,2). A new track has zero velocity. Units are m and m/s.
    """
    eye = pose[:2]
    seen = (np.linalg.norm(people - eye, axis=1) <= c.sensor_range) & ~occluded(
        eye, people, people, c.ped_radius
    )
    ids = np.flatnonzero(seen)
    for person in list(history):
        if person not in ids:
            del history[person]
    velocity = np.zeros((len(ids), 2))
    for i, person in enumerate(ids):
        samples = history.setdefault(
            person, deque(maxlen=1 + round(c.obs_window / c.dt))
        )
        samples.append(people[person].copy())
        if len(samples) > 1:
            velocity[i] = (samples[-1] - samples[0]) / ((len(samples) - 1) * c.dt)
    x = np.arange(c.ped_radius, c.length, c.grid_dx)
    sites = np.column_stack((x, np.full_like(x, c.oncoming_y)))
    visible = people[ids]
    eligible = np.linalg.norm(sites - eye, axis=1) <= c.sensor_range
    eligible &= occluded(eye, sites, visible, c.ped_radius)
    for xy in visible:
        eligible &= np.linalg.norm(sites - xy, axis=1) > 2 * c.ped_radius
    return dict(ids=ids, xy=visible.copy(), velocity=velocity, sites=sites[eligible])
