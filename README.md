# Bio-Inspired Resilient Collective Decision-Making and Allocation in Robot Swarms Under Contagious Attacks

Baike She, Yanwei Du, Patricio A. Vela and Matthew Hale

[Paper]([PAPER LINK]) | [Video](TODO) | [Data](../../releases)

<!-- TODO full videos, 10 files
agent-based M0, M1 and M2, 80 s each
50-robot simulator, M0, M1 and M2 side by side, seed 4007 at 8x
hardware M0, M1 and M2 overhead camera, raw
hardware M0, M1 and M2 with the logged states drawn on, 8x
-->

The data from the Robotarium simulator and hardware runs in the paper are in `data.zip` on the releases page.

<p align="center"><img src="docs/abm_teaser.gif" width="100%" alt="Agent-based simulation of 800 agents under M0, M1 and M2"></p>

A robot swarm chooses the best sites and allocates its robots across them while a contagious malicious state
spreads through the swarm. M0 is the nominal model, M1 adds the contagious attack and M2 adds the proposed
defense.

- `agent_based/` simulations with 800 agents
- `simulation/` 50 robots in the Robotarium simulator
- `hardware/` 18 robots on the physical [Robotarium](https://www.robotarium.gatech.edu)

## Installation

You need Python 3.10 or newer and [FFmpeg](https://ffmpeg.org).

```bash
git clone [REPOSITORY URL]
cd resilient-bio-inspired-collective-behavior
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

This also installs the [Robotarium Python simulator](https://github.com/robotarium/robotarium_python_simulator)
at the version we used.

## Agent-based simulations

```bash
cd agent_based
python abm.py --outdir m0                  # M0
python abm.py --outdir m1 --sir-on 1       # M1
python abm.py --outdir m2 [M2 OPTIONS]     # M2
python defense_sweep.py --outdir sweep     # all 27 combinations of the defense parameters
```

`abm.py` writes to `m0_V4/`
- `abm_first_run.mp4` animation of the first run
- `committed_overlay.png` agents committed to each site over time
- `undecided_overlay.png` undecided agents over time
- `sir_curves.png` susceptible, infected and recovered agents over time
- `goal_metrics_per_run.csv` metrics of every run

`defense_sweep.py` writes to `sweep_V3/`
- `combination_sweep_summary.csv` one row per combination
- `combination_sweep_per_run.csv` one row per run

## Robotarium simulator with 50 robots

<p align="center"><img src="docs/simulation.gif" width="100%" alt="Fifty robots in the Robotarium simulator under M0, M1 and M2"></p>

Colored rings mark the site each robot is committed to. Red crosses mark infected robots and green dots mark
recovered robots.

```bash
cd simulation
python run_experiments.py
```

This runs M0, M1 and M2 with the 20 seeds from the paper and prints how many runs succeed. Use `--models` and
`--seeds` to run a subset. Results go to `results_rerun/`
- `<model>_seed<seed>.npz` with `counts` for the robots committed to sites 1, 2, 4 and 3 and `sir` for the
  susceptible, infected and recovered robots at every time step
- `<model>_seed<seed>.json` summary of the run

## Robotarium hardware with 18 robots

<p align="center"><img src="docs/hardware.gif" width="100%" alt="Eighteen robots on the Robotarium under M0, M1 and M2"></p>

Colored rings mark the site each robot is committed to. Red crosses mark infected robots and green badges mark
recovered robots.

```bash
cd hardware
python m0_nominal.py      # or m1_attack.py and m2_defense.py
```

The scripts run in the simulator and on the Robotarium without changes. Each one prints SUCCESS or NO SUCCESS
and saves `result_<model>_seed4012.npz`.

To run on the real robots, submit the script on the [Robotarium](https://www.robotarium.gatech.edu) website
with 18 robots and add `abm_core.py` as an extra file. Read the returned log with `python read_log.py log.txt`.

## Citation

```bibtex
[BIBTEX]
```

## License

MIT License
