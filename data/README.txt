Data from the runs reported in the paper

agent_based/
800 agents with 20 runs for each parameter value. The file names are the ones the scripts in agent_based/ write.
  info_discount/  information discounting under the zealot attack, from info_discount_sweep.py
  mitigation/     transmission mitigation under the starvation attack, from mitigation_sweep.py
  repulsion/      repulsive motion under the starvation attack, from repulsion_sweep.py
  combined/       all 27 combinations of the three defenses, zealot and starvation attacks together, from defense_sweep.py
  *_summary.csv       one row per parameter value or combination, with means and confidence intervals
  *_per_run.csv       one row per run
  *_key_metrics.csv   the main metrics for each parameter value or combination
  top10_combinations.csv  the ten best combinations
The paper reports filled_by_T_mean (P_fill), all_low_cov_frac_postT_mean (C_low) and
ever_infected_frac_final_mean (F_inf).

simulation/
50 robots in the Robotarium simulator. Models m0, m1 and m2 with seeds 4000 to 4019.
<model>_seed<seed>.npz has one row per time step (3000 steps of 0.165 s)
  counts  robots committed to site 1, site 2, site 4 and site 3, in this column order
  sir     numbers of susceptible, infected and recovered robots
<model>_seed<seed>.json is a summary of the run
simulation/run_experiments.py compares each new run with the matching file here.

hardware/
18 robots on the Robotarium with seed 4012. One file per model, read from the log the Robotarium returned.
Arrays with one row per time step (2500 steps of 0.165 s)
  counts              robots committed to site 1, site 2, site 4 and site 3, in this column order
  sir                 numbers of susceptible, infected and recovered robots
  infected            number of infected robots
  commit              site of each robot in the same order as counts (0 to 3), or -1 when uncommitted
  state               per robot the values y (committed), k (site), s (advocated site, 1 to 4 in the order of counts, 0 when not advocating), I (infected) and R (recovered)
  poses               x, y and heading of each robot
Arrays that are fixed for the run
  initial_conditions  start poses of the robots
  sites_xy            positions of the sites in the same order as counts
  qualities           qualities of the sites in the same order as counts
  defence_tick        0 when the defense is on and -1 when it is off
