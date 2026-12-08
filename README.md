# Risk-Sensitive Maneuver Selection for Robot Navigation Among Pedestrians

*STL-Guided Flow Matching for Hallway Overtaking*

Jasper Wai Lam Matthe · University of Washington · 2026

A robot follows a slower pedestrian in a narrow hallway. It can stay behind the lead, peek into the oncoming lane, or pass. At each decision, a pretrained conditional flow matching (CFM) model generates candidate motions. Signal temporal logic (STL) guides each motion toward a maneuver. The planner uses Conditional Value at Risk to weigh the scoring of the candidates against the same possible pedestrian futures and executes one control interval.

This repository contains the simulation, frozen experiment design, and analysis for the thesis. It also exposes the four replaceable planner components described in Contribution 3.

## Install

Use Python 3.10, Git, and a C++ compiler. On macOS, install the Xcode Command Line Tools. On Linux, install your distribution’s C++ build tools and Python development headers. The commands below use a virtual environment on Apple silicon or Linux.

```bash
git clone https://github.com/jaspermatthe/risk-sensitive-stl-guided-cfm-maneuver-selection.git
cd risk-sensitive-stl-guided-cfm-maneuver-selection
python3.10 -m venv .venv
source .venv/bin/activate
python scripts/setup_cpu.py
python scripts/assets.py
```

On an Intel Mac, create the environment with the conda-forge CPU build of PyTorch. From the cloned repository, run:

```bash
conda create -n hallway -c conda-forge python=3.10 pip "pytorch=2.10.0=cpu*"
conda activate hallway
python scripts/setup_cpu.py
python scripts/assets.py
```

On Windows, use Python 3.10 and the Microsoft C++ Build Tools. The setup and study commands use the active Python interpreter.

The asset script downloads the pretrained CFM weights, model definition, and arguments from their original sources. It checks all three SHA-256 digests. The thesis used this model directly. [Model release](https://github.com/m-kazuki/cfm_mppi/tree/837083ecf5743d1f60d56929170d01c3246685a3) · [Asset manifest](assets/sources.json)

## Run one hallway scenario

```bash
python -m src.run one
python -m analysis.trajectory
```

Open `outputs/figures/trajectory.pdf`. The default case uses layout 51, seed 1453822083, Follow–Peek–Pass, and CVaR confidence 0.95. The runner prints the path to its compressed episode record. It contains the poses, pedestrian trajectories, maneuver choices, scores, and outcomes.

## Reproduce the full hallway study

From the repository root, run the study and build its tables and figures. These commands are the same on macOS and Linux.

```bash
python -m src.run all
python -m analysis.tables
python -m analysis.figures
python -m analysis.guidance
```

The first command uses one CPU worker. To run four cases at a time, use `python -m src.run all --workers 4`. Both commands use the same settings and reuse completed episodes with matching settings and source code.

Each layout fixes the initial pedestrian positions and the random seed. Comparing policies on the same layout lets us measure how the robot’s decision changes an encounter.

| Thesis question | Comparison |
| --- | --- |
| How does risk sensitivity change the decision to pass? | Run Follow–Pass and Follow–Peek–Pass at ten CVaR confidence levels on the same 400 layouts (8,000 episodes). Compare contact-free arrivals, completed merges, travel time, clearance, and pedestrian deviation. |
| What does overtaking gain over following the lead? | Run Follow-only on all 400 layouts. Compare it with the two passing policies at confidence 0.85, reusing their episodes from the confidence sweep. |
| Which clearance penalty influences the decision? | On 64 layouts, remove either the visible or hidden pedestrian risk term from Follow–Peek–Pass at two confidence levels (256 episodes). Then halve or double each weight separately for both passing policies at confidence 0.85 (512 episodes). Compare each change with the original weights on the same layouts. |
| Can the runner repeat a decision sequence? | Repeat both passing policies at two confidence levels on eight selected layouts (32 replays). Compare the rerun with its corresponding episode. Each layout contributes only once to the policy and risk comparisons. |

The Follow-only and risk comparisons add 1,168 episodes. Use `python -m src.run all --list` to inspect all 9,200 case IDs. Tables go to `outputs/tables/` and figures to `outputs/figures/`.

| Output | Command |
| --- | --- |
| Policy outcomes, paired confidence intervals, risk-weight comparisons, and replay checks | `python -m analysis.tables` |
| Confidence sweeps, time versus pedestrian deviation, selected encounters, and risk effects | `python -m analysis.figures` |
| Fixed-lead paths and prescribed lane switches | `python -m analysis.guidance` |
| Control-loop examples and the worked scoring table | `python -m analysis.methods` |
| Background STL guidance and ORCA worked examples | `python -m analysis.obstacle` and `python -m analysis.orca` |

## Replace one component

| Component | What crosses its interface |
| --- | --- |
| [Forecaster](src/forecast.py) | The current observation and forecast seed produce visible paths, hidden paths, and an occupancy mask. All candidates at that tick use the same futures. |
| [Motion generator](src/generation.py) | The robot state, motion history, goal, eligible maneuvers, and path seed produce candidate paths and controls over a common horizon. |
| [Guidance rule](src/guidance.py) | A maneuver and lead track define the rule. During flow integration, its smooth robustness supplies gradients. After integration, exact robustness is recorded. |
| [Scorer](src/scoring.py) | Candidate paths and pedestrian futures produce visible and hidden clearance losses. The risk measure reduces each set of losses to one value. The scorer combines risk and progress. |

To change only maneuver eligibility, select `--policy no_peek` (Follow–Pass), `--policy guided` (Follow–Peek–Pass), or `--policy follow_only`. All use the same model and scoring code. To supply a different forecaster, generator, guide, or score, pass a module to `--components`. The module must define `build_components()` and return a [Components](src/planner.py) instance with the desired replacement. The controller and generator both read the case configuration derived from [settings.json](configs/settings.json).

## Sources

The original work is Jasper Wai Lam Matthe’s 2026 University of Washington thesis, *Risk-Sensitive Maneuver Selection for Robot Navigation Among Pedestrians*.

The simulator uses the released model of Mizuta and Leung, STLCG++ for differentiable STL, and RVO2 for pedestrian motion. [CFM-MPPI](https://github.com/m-kazuki/cfm_mppi) · [STLCG++](https://uw-ctrl.github.io/stlcg/) · [Python-RVO2](https://github.com/sybrenstuvel/Python-RVO2/tree/c2c46ba8d59556aa10faf03479293236efea154d)
