# Risk-Sensitive Maneuver Selection for Robot Navigation Among Pedestrians

*STL-Guided Flow Matching for Hallway Overtaking*

Jasper Matthé · University of Washington · 2026

A robot follows a slower pedestrian in a narrow hallway. It can stay behind the lead, peek into the oncoming lane, or pass. At each decision, a pretrained conditional flow matching (CFM) model generates candidate motions. Signal temporal logic (STL) guides each motion toward a maneuver. The planner uses Conditional Value at Risk to weigh the scoring of the candidates against the same possible pedestrian futures and executes one control interval.

This repository contains the simulation, frozen experiment design, and analysis for the thesis. It also exposes the four replaceable planner components described in Contribution 3.

## Install

Use Python 3.10, Git, and a C++ compiler. The original experiments used CPU PyTorch 2.10.0 and one computational thread per worker. On macOS, the Xcode Command Line Tools supply the compiler. On Linux, install the C++ build tools and Python development headers for your distribution.

```bash
git clone https://github.com/jaspermatthe/risk-sensitive-stl-guided-cfm-maneuver-selection.git
cd risk-sensitive-stl-guided-cfm-maneuver-selection
python3.10 -m venv .venv
source .venv/bin/activate
./scripts/setup.sh
python scripts/assets.py
```

The last command downloads the pretrained CFM weights, model definition, and arguments from their original sources. It checks all three SHA-256 digests. The thesis used this model directly. If you already have the three files, import them with `python scripts/assets.py --from-dir /path/to/assets`. [Model release](https://github.com/m-kazuki/cfm_mppi/tree/837083ecf5743d1f60d56929170d01c3246685a3) · [Asset manifest](assets/sources.json)

## Run one hallway encounter

```bash
python -m src.run one
python -m analysis.trajectory
```

Open `outputs/figures/trajectory.pdf`. The default case uses layout 51, seed 1453822083, Follow–Peek–Pass, and CVaR confidence 0.95. The runner prints the path to its compressed episode record. It contains the poses, pedestrian trajectories, maneuver choices, scores, and outcomes.

**Release check.** Layout 51 reached the goal without contact on both Apple silicon and the thesis Linux system. Arrival times were 21.4 s and 21.5 s, respectively. The trajectories differed. [Single-episode comparison](docs/verification.md#outcome-on-apple-silicon)

## Reproduce the full study

Choose one of the following commands. Run the workstation command from the repository root with the environment active.

| Environment | Command |
| --- | --- |
| Workstation with four workers | `python -m src.run all --workers 4` |
| Slurm cluster with one worker per array task | `sbatch scripts/study.slurm` |

For Slurm, clone and install on a filesystem shared with the compute nodes. Activate the environment before submission. Add your site's account and partition options to `sbatch`. Set `STUDY_OUTPUT` to a shared output directory if required. Both routes read the same 400 layouts and case definitions. Rerunning a command reuses completed records with matching provenance.

The study comprises 8,000 original episodes, 1,168 follow-up analysis episodes, and 32 control replays. To inspect the workload without running it, use `python -m src.run all --list`. The median recorded runtime for 4,965 fresh cases in the original defense index was about eight minutes per case. Hardware, load, and the maneuver sequence affect runtime. Allow space for thousands of compressed episode files.

Once the cases finish, generate the empirical tables and figures:

```bash
python -m analysis.tables
python -m analysis.figures
python -m analysis.guidance
```

Tables go to `outputs/tables/` and figures go to `outputs/figures/`. Use `--output /path/to/study` on each command if your runs use another directory. The results index covers the worked methods examples, figure inputs, populations, units, and bootstrap seeds. [Thesis results and commands](docs/results.md)

## Replace one component

```mermaid
flowchart LR
    O[Observation] --> F[Pedestrian forecaster]
    O --> G[Motion generator]
    P[Maneuver eligibility] --> G
    U[Maneuver guidance] -->|During generation| G
    F -->|Shared futures| S[Scorer]
    G -->|Candidate paths| S
    S --> E[Execute one control interval]
    E --> R[Pedestrians respond]
    R --> O
```

| Component | What crosses its interface |
| --- | --- |
| [Forecaster](src/forecast.py) | The current observation and forecast seed produce visible paths, hidden paths, and an occupancy mask. All candidates at that tick use the same futures. |
| [Motion generator](src/generation.py) | The robot state, motion history, goal, eligible maneuvers, and path seed produce candidate paths and controls over a common horizon. |
| [Guidance rule](src/guidance.py) | A maneuver and lead track define the rule. During flow integration, its smooth robustness supplies gradients. After integration, exact robustness is recorded. |
| [Scorer](src/scoring.py) | Candidate paths and pedestrian futures produce visible and hidden clearance losses. The risk measure reduces each set of losses to one value. The scorer combines risk and progress. |

To change only maneuver eligibility, select `--policy no_peek` (Follow–Pass), `--policy guided` (Follow–Peek–Pass), or `--policy follow_only`. All use the same model and scoring code. To supply a different forecaster, generator, guide, or score, pass a module to `--components`. [Worked extension and interface details](docs/components.md)

## Sources

The original work is Jasper Matthé’s 2026 University of Washington thesis, *Risk-Sensitive Maneuver Selection for Robot Navigation Among Pedestrians*. The implementation follows the archived source snapshot used for the matched follow-up runs, including changes made after the defense Git revision. [Source provenance and release check](docs/verification.md)

The simulator uses the released model of Mizuta and Leung, STLCG++ for differentiable STL, and RVO2 for pedestrian motion. [CFM-MPPI](https://github.com/m-kazuki/cfm_mppi) · [STLCG++](https://uw-ctrl.github.io/stlcg/) · [Python-RVO2](https://github.com/sybrenstuvel/Python-RVO2/tree/c2c46ba8d59556aa10faf03479293236efea154d)
