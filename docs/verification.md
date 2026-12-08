# Source and verification

The simulation comes from the frozen working files included with the December 4, 2026 experiment handoff. The archived defense Git revision was `667f538b8001a4ba44695696fc157ce51968cafa`. It did not contain all files used in the study. The SHA-256 of the follow-up run source archive is `69d36d1959cf18f28990c8ed000ed9f618507bf0bb59ab55fe3288e89a0ed877`.

The release selects the 400 layouts in the December 7 manuscript from the larger layout pool. The layout IDs and seeds match the manuscript manifest. The full design has 9,200 distinct case paths. Per-tick path and forecast seeds come from separate streams. The original run used PyTorch 2.10.0+cpu on Linux.

## Single-episode comparison

The release check uses layout 51, layout seed 1453822083, the guided policy, confidence 0.95, and the original visible and hidden risk weights. A fresh checkout imported the original model assets and checked all three digests. A separate setup check downloaded those same assets from their published sources.

The comparison reads the new episode and its original thesis counterpart. It checks the maneuver and selected draw at each decision, executed poses, and final outcomes. Wall-clock timing varies by machine. The archive stays outside the repository.

```bash
python scripts/compare.py \
  outputs/defense/051/guided/a0.95-v20-h19.5/episode.json.gz \
  /path/to/original/episode.json.gz
```

The tool reports the first differing decision and pose, the maximum position difference on common ticks, and any differing outcomes. Its exit status is zero for an exact match.

### Outcome on Apple silicon

One clean-checkout CPU simulation of layout 51 completed in 8 min 47 s with Python 3.10 and PyTorch 2.10.0. The Mac run and the Linux thesis record both reached the goal without pedestrian or wall contact. Neither completed a merge.

| Measurement | Mac rerun | Thesis record |
| --- | ---: | ---: |
| Time to goal | 21.4 s | 21.5 s |
| Minimum swept pedestrian clearance | 7.80 cm | 6.92 cm |

The executed trajectories differed. The selected candidate first differed at tick 5. The maneuver label first differed at tick 191. The largest robot position difference at a shared tick was 0.373 m. The no-robot pedestrian trajectory matched exactly over the shared interval.

As a diagnostic, the frozen pre-refactor generator evaluated the original tick-zero inputs on the Mac. All its candidate paths and controls matched the refactored Mac run exactly. Those same outputs differed from the Linux archive. This shows that the first numerical difference also occurs with the original code on this machine. The comparison does not establish the cause of every later difference.

This check covered one complete simulation. The workstation and Slurm commands describe how to run all 9,200 cases. The full study and the resulting aggregate figures and tables were not run as release checks.
