# Reproduce a thesis result

Run the commands from the repository root with the virtual environment active. Each command accepts `--output PATH`. The default directory is `outputs/`. The tables and figures use records generated on the reader’s machine.

## Published experiments

| Experiment | Cases | Inputs |
| --- | ---: | --- |
| Confidence sweep | 8,000 | 400 layouts × two policies × ten confidence levels |
| Follow-only comparison | 400 | The same 400 layouts at confidence 0.85 |
| Risk-term ablations | 256 | 64 layouts × two confidences × two ablations of Follow–Peek–Pass |
| Risk-weight comparisons | 512 | 64 layouts × two policies × four weight changes at confidence 0.85 |
| Control replays | 32 | Repeated original cases in the follow-up manifest |
| **Full run** | **9,200** | Counts include the 32 controls once in the follow-up |

The 64-layout subset contains eight layouts per gap pattern. The three published policies use the same observation model and the same CFM weights. [Layout inputs](../configs/layouts.json) · [Follow-up design](../configs/followup.csv) · [Resolved defaults](../configs/settings.json)

## Commands and outputs

| Thesis figure or table | Command | Files under the output directory |
| --- | --- | --- |
| Fixed-lead paths at four speeds and prescribed lane switches | `python -m analysis.guidance` | `figures/fixed-lead-speed-grid.pdf`, `figures/lane-switch.pdf` |
| Fixed-confidence comparison and appendix maneuver counts | `python -m analysis.tables` | `tables/fixed-confidence.csv` |
| Confidence summaries and paired intervals | `python -m analysis.tables` | `tables/confidence-summary.csv`, `tables/confidence-pairs.csv` |
| Ablations and weight sweep, including original weights on the same 64 layouts | `python -m analysis.tables` | `tables/risk-conditions.csv`, `tables/risk-effects.csv` |
| Three policies on layout 3, and the gap encounter on layout 15 | `python -m analysis.figures` | `figures/three-planners.pdf`, `figures/gap-encounter.pdf` |
| Confidence sweep, continuous outcomes, and arrival time versus pedestrian deviation | `python -m analysis.figures` | `figures/sweep-rates.pdf`, `figures/sweep-cont.pdf`, `figures/time-vs-deviation.pdf` |
| Paired effects of ablating or reweighting risk | `python -m analysis.figures` | `figures/risk-term-effects.pdf` |
| Four example starting layouts | `python -m analysis.figures` | `figures/initial-layouts.pdf` |
| Methods control-loop examples and best draw for each maneuver | `python -m analysis.methods` | `figures/control-loop-examples.pdf`, `tables/worked-scores.csv` |
| Background worked example of STL guidance around a circular obstacle | `python -m analysis.obstacle` | `figures/stl-guidance-snapshots.pdf` |
| Background ORCA example and velocity construction | `python -m analysis.orca` | `figures/orca-offset-encounter.pdf`, `figures/orca-construction.pdf` |

`analysis.tables` reads the complete case list and stops at the first missing episode. Run it before `analysis.figures`. The setup tables report the values in `configs/settings.json` and the frozen initial positions. The guidance and background examples can run independently of the cohort. For the methods table alone, the required episode is `python -m src.run one --layout 3 --policy guided --alpha .925`. The methods command then generates the short, single-draw illustrations for the control-loop panels.

## Match the inputs and units

- **Maneuver guidance.** The fixed-lead example uses seed 2 and draw 1 over six seconds. The switch examples use seed 2 and draws 2 and 1. The lead speed is 0.8 m/s, and the new maneuver starts at tick 22.
- **Single encounters.** The three-policy comparison uses layout 3 at confidence 0.85 and shows ticks 21 and 90. The gap example uses layout 15 at confidence 0.925 and measures swept body clearance between samples.
- **Method examples.** The forecast uses layout 3 at confidence 0.90 and tick 7. The response example uses layout 77 at confidence zero and tick 24. Both illustrations use one draw per maneuver during the simulation. The worked score table uses the standard three draws at tick 1 of layout 3, confidence 0.925.
- **Original paired comparisons.** Within each confidence, resample 400 layout IDs with replacement while keeping the two policies paired. The analysis uses 4,000 draws and NumPy seed 62110. Results are Follow–Peek–Pass minus Follow–Pass. Binary effects use percentage points. The summary and interval files use centimeters for distances.
- **Follow-up comparisons.** Compare the modified condition with the original weights on the same layouts. The analysis resamples eligible pairs within each gap pattern, with 4,000 draws and seed 62111. The effects file uses meters for distances. The conditions file reports centimeters. Filter `alpha`, `policy`, `visible`, and `hidden` to select a row.
- **Replay controls.** The 32 controls have the original weights and appear in the follow-up directory. The analysis excludes them from the 1,168 follow-up analysis episodes. You can compare any two corresponding episode files with `python scripts/compare.py RERUN THESIS`.
