# Changing the planner

The controller updates its pedestrian tracks, determines maneuver eligibility, and samples two independent random streams from the layout seed and physical tick. The path generator shares the initial noise draw across eligible maneuvers. The scorer sees one forecast ensemble per tick. After selection, the robot executes the first control and the pedestrians respond. [Control loop and component defaults](../src/planner.py)

## Compare two thesis policies

```bash
python -m src.run one --layout 51 --alpha .95 --policy guided
python -m src.run one --layout 51 --alpha .95 --policy no_peek
```

Follow–Peek–Pass offers Peek and requires it before Pass. Follow–Pass can enter Pass directly. The policy affects which candidates are eligible. Different executed controls can produce different observations on the next tick.

## Use an alternative risk measure

Place the following example in `mean_score.py` in the repository root. This example gives every sampled clearance loss equal weight while keeping the generator, guide, forecast, and progress term fixed.

```python
from functools import partial
from src.planner import Components
from src.scoring import score_candidates


def mean_loss(losses, alpha):
    return float(losses.mean())


def build_components():
    return Components(score=partial(score_candidates, risk_measure=mean_loss))
```

```bash
python -m src.run one --components mean_score --output outputs/mean-risk
```

The risk function receives one loss per sampled future, in meters, and the configured confidence. The default measure averages the worst fraction of losses at that confidence, including the fractional boundary sample. The mean example ignores confidence. An entropic-risk comparison could use the same inputs. The released thesis experiments use CVaR. [Scoring implementation](../src/scoring.py)

## Inputs and outputs

- **Forecaster.** Override `Components.forecast`. Return visible positions shaped `[F, P, H+1, 2]`, hidden positions shaped `[F, H+1, 2]`, and `F` flags for occupied hidden futures. Coordinates are in meters. The first sample is the current time.
- **Motion generator.** Override `Components.generate`. Return a list in maneuver and draw order. Each candidate supplies its mode, draw, path, controls, and robustness diagnostics. The path contains `[x, y, heading]` at the initial state and each future tick. Controls contain forward speed and yaw rate. Supply `load_generator` to initialize another model once per worker. The loader receives the device and returns the generator state and its scale. Use the default generator signature and record keys as the interface.
- **Guidance rule.** Override `Components.guide` to replace the maneuver formula. It receives the maneuver, lead trajectory, and guidance settings. The returned function accepts a batch of paths, supplies a differentiable value during integration, and accepts `approx_method="true"` for the final diagnostic. Wall and progress terms and the Pass-specific guidance terms are visible in the generator.
- **Scorer.** Override `Components.score` to replace the whole scoring function. Return one row per candidate in the incoming order, with a finite cost `J`, mode, draw, and diagnostics. The controller applies the full-path wall check and deterministic tie order before execution.

Use a separate output directory for each extension. The runner records the factory module and its digest. Keep the revision of any additional modules or weights with the experiment.
