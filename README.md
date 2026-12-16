# Bio-Inspired Resilient Collective Decision-Making and Allocation in Robot Swarms Under Contagious Attacks

Baike She, Yanwei Du, Patricio A. Vela, and Matthew Hale

[Paper](https://arxiv.org/abs/2612.19354) | [Video](https://github.com/baikeshe/BioInspired-Swarms/releases/tag/v1.0) | [Data](data)

<p align="center"><img src="docs/abm_teaser.gif" width="100%" alt="Agent-based simulation of 800 agents under M0, M1, and M2"></p>

A robot swarm chooses the best sites and allocates its robots across them while a contagious malicious state spreads through the swarm. M0 is the nominal model, M1 adds the contagious attack, and M2 adds the proposed defense.

- `agent_based/` simulations with 800 agents
- `simulation/` 50 robots in the Robotarium simulator
- `hardware/` 18 robots on the physical [Robotarium](https://www.robotarium.gatech.edu)
- `data/` results of the runs in the paper, described in `data/README.txt`

## Installation

You need Python 3.10 or newer and [FFmpeg](https://ffmpeg.org).

```bash
git clone https://github.com/baikeshe/BioInspired-Swarms.git
cd resilient-bio-inspired-collective-behavior
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` also installs the [Robotarium Python simulator](https://github.com/robotarium/robotarium_python_simulator) at the version we used.

## Agent-based simulations

```bash
cd agent_based
python abm.py --outdir m0                  # M0
python abm.py --outdir m1 --sir-on 1       # M1
python abm.py --outdir m2 --sir-on 1 --mit-info-wI 0.05 --mit-mask-mu 0.22 --mit-eta-repel 0.005   # M2
```

`abm.py` does 3 runs by default (`--runs`) and writes to `<outdir>_V4/`, for example `m0_V4/`
- `abm_first_run.mp4` animation of the first run
- `committed_overlay.png` agents committed to each site over time
- `undecided_overlay.png` undecided agents over time
- `sir_curves.png` susceptible, infected, and recovered agents over time (M1 and M2 only)
- `goal_metrics_per_run.csv` metrics of every run

Each defense sweep does 20 runs per parameter value.

```bash
python info_discount_sweep.py --outdir info_discount   # information discounting, zealot attack
python mitigation_sweep.py --outdir mitigation         # transmission mitigation, starvation attack
python repulsion_sweep.py --outdir repulsion           # repulsive motion, starvation attack
python defense_sweep.py --outdir combined              # combinations of the three defenses, under both attacks
```

The sweeps write

- `info_discount/` `wI_sweep_summary.csv` and `wI_key_metrics.csv`
- `mitigation/` `mu_sweep_summary.csv`, `mu_sweep_per_run.csv`, and `mu_key_metrics.csv`
- `repulsion_V3/` `eta_sweep_summary.csv`, `eta_sweep_per_run.csv`, and `eta_key_metrics.csv`
- `combined_V3/` `combination_sweep_summary.csv`, `combination_sweep_per_run.csv`,
  `combination_key_metrics.csv`, and `top10_combinations.csv`

The paper reports `filled_by_T_mean` (P_fill), `all_low_cov_frac_postT_mean` (C_low), and
`ever_infected_frac_final_mean` (F_inf). Our results are in `data/agent_based/`.

## Robotarium simulator with 50 mobile robots

<p align="center"><img src="docs/simulation.gif" width="100%" alt="Fifty robots in the Robotarium simulator under M0, M1, and M2"></p>

Colored rings mark the site each robot is committed to. Red crosses mark infected robots and green dots mark recovered robots.

```bash
cd simulation
python run_experiments.py
```

This script runs M0, M1, and M2 using the 20 seeds from the paper and reports the number of successful runs for each model. A run is successful if sites 1 and 2 each hold an average of at least 18 robots over the second half of the run. Use `--models` and `--seeds` to select a subset of models and seeds. Results are saved to `results_rerun/`.

- `<model>_seed<seed>.npz` with `counts` for the robots committed to each site (columns are sites 1, 2, 4, and 3) and `sir` for the susceptible, infected, and recovered robots at every time step
- `<model>_seed<seed>.json` with success, the second-half means at sites 1 and 2, the final counts, and the number of infected robots (ever, at the peak, and at the end)

The runs from the paper are in `data/simulation/`. To print their success counts and infection numbers without running anything, use

```bash
python run_experiments.py --summary ../data/simulation
```

## Robotarium hardware with 18 mobile robots

<p align="center"><img src="docs/hardware.gif" width="100%" alt="Eighteen robots on the Robotarium under M0, M1, and M2"></p>

Each colored ring indicates the site to which a robot is committed. Red crosses mark infected robots, and green badges mark recovered robots.

```bash
cd hardware
python m0_nominal.py      # or m1_attack.py and m2_defense.py
```

The scripts run in the simulator and on the Robotarium without changes. Each one prints SUCCESS or NO SUCCESS.
A run succeeds when sites 1 and 2 each hold at least 4 robots on average over the second half of the run.
`m0_nominal.py`, for example, saves

- `result_m0_nominal_seed4012.npz` contains `counts`, `sir`, `commit`, `infected`, `state`, and `poses` at every time step, along with the initial robot poses, site positions, and site qualities.

- `result_m0_nominal_seed4012.json` records whether the run succeeded, the average commitment counts at sites 1 and 2 over the second half of the run, the final commitment counts, the total number of robots ever infected, the peak number of simultaneously infected robots, and the number still infected at the end of the run.

To run the script on real robots, submit it through the [Robotarium](https://www.robotarium.gatech.edu) website, select 18 robots, and add `abm_core.py` as an additional file. Then read the returned log.

```bash
python read_log.py log.txt
```

The script saves `log.npz` with the same arrays as the npz above and prints the final counts, the second-half means at sites 1 and 2, and the number of robots ever infected.

Our three runs on real robots are in `data/hardware/`, one npz file per model.

## Citation

If you find this work useful, please cite our paper:

```bibtex
@misc{she2026bioinspired,
  title         = {{Bio-Inspired Resilient Collective Decision-Making and Allocation in Robot Swarms Under Contagious Attacks}},
  author        = {She, Baike and Du, Yanwei and Vela, Patricio A. and Hale, Matthew},
  year          = {2026},
  eprint        = {2612.19354},
  archivePrefix = {arXiv},
  primaryClass  = {eess.SY},
  doi           = {10.48550/arXiv.2612.19354},
  url           = {https://arxiv.org/abs/2612.19354}
}
```

## License

MIT License
