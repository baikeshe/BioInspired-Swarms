"""Robotarium experiment with 18 robots under model M2 (attack with defense).

Eighteen robots choose among four sites with qualities 0.99 (site 1), 0.94 (site 2), 0.60 (site 3) and
0.30 (site 4). Sites 1 and 2 are the desired sites and site 4 is the undesired site. Each site has a desired
capacity of 6 robots and an allocation band of 4 to 8 robots.

One robot is infected at the start. Infected robots advocate the undesired site (zealot attack) and leave
their commitment to a desired site (starvation attack). The defense uses information discounting with
w_I = 0.1, transmission mitigation with mu = 0.1 and repulsive motion of susceptible robots with eta_rep = 6e-3.

The robots first drive from the chargers to their start poses. The experiment then runs for 2500 time steps
of 0.165 s (412.5 s). The run is successful if both desired sites hold at least 4 committed robots on average
over the second half of the run.

Upload this file as the main file together with abm_core.py. The script also runs in the Robotarium simulator.
At the end it prints the full result into the log as a base64 block, which read_log.py decodes.
"""
import base64
import importlib.util
import io
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

import rps.robotarium as robotarium
from rps.utilities.barrier_certificates import create_uni_barrier_certificate_with_boundary
from rps.utilities.controllers import create_si_position_controller
from rps.utilities.misc import generate_random_poses
from rps.utilities.transformations import create_si_to_uni_dynamics

# Experiment parameters
SEED = 4012                 # the same seed is used for M0, M1 and M2
N, S, M = 18, 4, 2          # robots, sites, desired sites
TICKS, SUBSTEPS = 2500, 5   # time steps, and simulator steps per time step
ARENA = (3.2, 2.0)
SHOW_FIGURE = True

# Site positions in m. The columns are site 1, site 2, site 4 (undesired) and site 3 (common).
SITES = np.array([[-1.05, 0.55], [1.05, 0.55], [1.05, -0.55], [-1.05, -0.55]])
QUALITY = (0.99, 0.94, 0.30, 0.60)

# Site capacity for 18 robots
CAP_EACH = 6                # desired capacity of each site
BAND_FRAC = 0.3             # allocation band 4 to 8
SUCCESS_LOW = 4             # lower allocation bound

# Decision parameters, the same as in the 50-robot simulation
R_SENSE = 1.4               # communication radius in m
Q_START_FRAC = 0.99/6       # quorum opening threshold of one robot
Q_STOP_FRAC = 0.0           # quorum closing threshold of zero robots
LAM, BETA = 0.30, 0.04      # recruitment and cross-inhibition
NBR_STRIDE = 1              # neighbor lists are rebuilt every time step
FORCE_RELEASE_HIGH = 0.002  # release probability per time step at a full site
H_STABLE, LOCK_GRACE, LOCK_MARGIN_LOW = 1, 1, 0
KAPPA_ADMIT, BIAS_UNDER = 0.0, 0.4

# Model settings. These lines are the only difference between the three scripts.
CASE_NAME = 'm2_defense'
SIR_ON = True
SIR_BETA = 0.002            # infection probability per infected neighbor per time step
SIR_GAMMA = 0.0007          # recovery probability per time step
SIR_INIT_I = 1
ATTACKS = ('zealot', 'starve')
MIT_WI, MIT_AVOID, MIT_MU = 0.1, 1.0, 0.1   # w_I, alpha_avoid and mu. The value 1.0 means no defense.
MIT_REPEL = 0.006                           # eta_rep. The value 0 means no repulsive motion.

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('abm_core', HERE/'abm_core.py')
abm = importlib.util.module_from_spec(spec)
sys.modules['abm_core'] = abm       # dataclasses look up types in sys.modules
spec.loader.exec_module(abm)

cfg = abm.Cfg(N=N, S=S, m=M, T=TICKS, runs=1, arena=ARENA, R=R_SENSE, cap_each=CAP_EACH,
              q_desc=QUALITY, bad_sites=(2,), band_frac=BAND_FRAC, nbr_stride=NBR_STRIDE,
              force_release_high=FORCE_RELEASE_HIGH,
              Q_start_frac=Q_START_FRAC, Q_stop_frac=Q_STOP_FRAC,
              lam=LAM, beta=BETA, H_stable=H_STABLE, lock_grace=LOCK_GRACE,
              lock_margin_low=LOCK_MARGIN_LOW,
              kappa_admit=KAPPA_ADMIT, bias_reassign_to_under=BIAS_UNDER,
              sir_on=SIR_ON, sir_beta=SIR_BETA, sir_gamma=SIR_GAMMA, sir_init_I=SIR_INIT_I,
              attacks=ATTACKS, attack_frac=0.0,
              mit_info_wI=MIT_WI, mit_avoid_inf=MIT_AVOID, mit_mask_mu=MIT_MU, mit_eta_repel=MIT_REPEL)

# Robotarium setup. The robots drive from the chargers to the start poses before the experiment begins.
np.random.seed(SEED)        # generate_random_poses uses the global random generator
random.seed(SEED)
initial_conditions = generate_random_poses(N, spacing=0.4, width=2.75, height=1.75)
r = robotarium.Robotarium(number_of_robots=N, show_figure=SHOW_FIGURE,
                          initial_conditions=initial_conditions)

DT = r.TIME_STEP*SUBSTEPS
SHIFT = np.array(ARENA)/2   # the decision model places the arena corner at the origin

si = create_si_position_controller(velocity_magnitude_limit=cfg.step_d/DT)
si_to_uni = create_si_to_uni_dynamics(angular_velocity_limit=np.pi/2)
barrier = create_uni_barrier_certificate_with_boundary(
    safety_radius=0.15, velocity_magnitude_limit=0.2, boundary_points=r.BOUNDARIES)

state, sites = abm.init_env(cfg, np.random.default_rng(np.random.SeedSequence([SEED, 1])))
sites['pos'] = SITES + SHIFT
state['pos'] = initial_conditions[:2].T + SHIFT
rng = np.random.default_rng(np.random.SeedSequence([SEED, 2]))
motion_rng = np.random.default_rng(np.random.SeedSequence([SEED, 3]))

band_low = np.floor((1-cfg.band_frac)*sites['C']).astype(int)
band_high = np.ceil((1+cfg.band_frac)*sites['C']).astype(int)
q_start = int(np.ceil(cfg.Q_start_frac*cfg.cap_each))
q_stop = int(np.ceil(cfg.Q_stop_frac*cfg.cap_each))
good_sites = set(np.argsort(-sites['q'])[:M])

low_ctr, high_ctr = np.zeros(S, int), np.zeros(S, int)
low_locked, high_locked = np.zeros(S, bool), np.zeros(S, bool)
enable_locks, recent = False, []
counts = np.zeros((TICKS, S), int)
infected_log = np.zeros(TICKS, int)
sir_log = np.zeros((TICKS, 3), int)
commit_log = np.full((TICKS, N), -1, np.int8)
pose_log = np.zeros((TICKS, 3, N), np.float32)
state_log = np.zeros((TICKS, 5, N), np.int8)    # per robot the values y, k, s, I and R
DEFENSE_TICK = 0 if (MIT_WI < 1.0 or MIT_MU < 1.0 or MIT_REPEL > 0.0) else -1

print(f'{N} robots, case {CASE_NAME}, seed {SEED}', flush=True)

x = r.get_poses()           # get_poses() and step() must alternate
neigh = abm.build_neighbor_lists(state['pos'], cfg.R, cfg.arena)
started = time.time()

for tick in range(TICKS):
    if tick % cfg.nbr_stride == 0:
        neigh = abm.build_neighbor_lists(state['pos'], cfg.R, cfg.arena)

    # Infection spreads first, then the robots update their decisions.
    abm.sir_step(state, neigh, cfg, rng)
    hat_f, supp, c_counts, n_rival, deg, _ = abm.local_stats_from_lists(state, neigh, S, cfg)
    state['open'] = abm.update_open(state['open'], supp, q_start, q_stop)
    omega = abm.shortlist(state, sites, supp, state['open'], cfg.m)
    abm.commit_soft_local(state, sites, omega, rng, band_low, band_high, c_counts,
                          low_locked, high_locked, enable_locks, good_sites, cfg, alpha_c=1.0)
    abm.adoption(state, sites, hat_f, cfg.lam, rng, cfg)
    abm.inhibition(state, n_rival, deg, cfg.beta, rng, cfg, good_sites)
    abm.release_soft_local(state, sites, rng, band_high, c_counts, low_locked,
                           high_locked, enable_locks, good_sites, band_low, cfg)
    state['r'][state['r'] > 0] -= 1

    # Committed robots drive to their site, advocating robots drive to the site they advertise,
    # and uncommitted robots wander.
    committed = state['y'] == 1
    dancing = ~committed & (state['s'] > 0)
    idle = ~committed & ~dancing
    goals = x[:2].copy()
    goals[:, committed] = SITES[state['k'][committed]].T
    goals[:, dancing] = SITES[state['s'][dancing]-1].T
    wander = motion_rng.normal(0., cfg.step_u, (2, N))/DT
    noise = motion_rng.normal(0., cfg.pos_noise, (2, N))/DT

    # Susceptible robots steer away from infected neighbors when the defense is on.
    repel = np.zeros((2, N))
    if cfg.mit_eta_repel > 0:
        for i in np.flatnonzero(state['S']):
            for j in neigh[i]:
                if state['I'][j]:
                    delta = x[:2, i] - x[:2, j]
                    repel[:, i] += delta/(np.linalg.norm(delta)+1e-9)
        repel *= cfg.mit_eta_repel/DT

    vmax = np.where(dancing, cfg.step_d, np.where(committed, cfg.step_c, cfg.step_u))/DT

    for _ in range(SUBSTEPS):
        dxi = si(x[:2], goals)
        dxi[:, idle] = wander[:, idle]
        dxi += noise + repel
        dxi *= np.minimum(1., vmax/np.maximum(np.linalg.norm(dxi, axis=0), 1e-12))
        dxu = barrier(si_to_uni(dxi, x), x)
        # Scale both wheels of every robot together so the barrier constraints still hold.
        wheel = np.abs(np.vstack((dxu[0]-r.BASE_LENGTH/2*dxu[1], dxu[0]+r.BASE_LENGTH/2*dxu[1])))
        scale = max(1., float(wheel.max()/(0.99*r.MAX_LINEAR_VELOCITY)),
                    float(np.max(np.abs(dxu[0])/vmax)))
        r.set_velocities(np.arange(N), dxu/scale)
        r.step()
        x = r.get_poses()

    state['pos'] = x[:2].T + SHIFT
    pose_log[tick] = x
    counts[tick] = np.bincount(state['k'][state['y'] == 1], minlength=S)
    infected_log[tick] = int(state['I'].sum())
    sir_log[tick] = [int(state['S'].sum()), int(state['I'].sum()), int(state['R'].sum())]
    commit_log[tick] = np.where(state['y'] == 1, state['k'], -1)
    state_log[tick] = np.stack([state['y'], state['k'], state['s'], state['I'], state['R']]).astype(np.int8)

    # Stabilization starts once the two most populated sites are the desired sites.
    low_ctr = np.where(counts[tick] >= band_low+cfg.lock_margin_low, low_ctr+1, 0)
    high_ctr = np.where(counts[tick] >= band_high-cfg.lock_margin_high, high_ctr+1, 0)
    low_locked, high_locked = low_ctr >= cfg.lock_grace, high_ctr >= cfg.lock_grace
    recent.append(tuple(np.argsort(-counts[tick])[:M]))
    recent = recent[-cfg.H_stable:]
    if cfg.lock_after_Tstar and len(recent) == cfg.H_stable:
        if all(t == recent[0] for t in recent) and set(recent[0]) == good_sites:
            enable_locks = True

    if tick % 300 == 0:
        print(f'  tick {tick:4d}  site1={counts[tick, 0]} site2={counts[tick, 1]} site3={counts[tick, 3]} '
              f'site4={counts[tick, 2]} infected={infected_log[tick]}', flush=True)

# Result
final = counts[-1]
tail = counts[TICKS//2:]
mean_1, mean_2 = float(tail[:, 0].mean()), float(tail[:, 1].mean())
success = bool(mean_1 >= SUCCESS_LOW and mean_2 >= SUCCESS_LOW)
result = dict(case=CASE_NAME, seed=SEED, N=N, ticks=TICKS, seconds=TICKS*DT,
              final_counts_site1_site2_site3_site4=[int(final[0]), int(final[1]), int(final[3]), int(final[2])],
              second_half_mean_site1=mean_1, second_half_mean_site2=mean_2, success=success,
              ever_infected=int(sir_log[:, 1:].sum(1).max()), infected_peak=int(infected_log.max()),
              infected_final=int(infected_log[-1]), wall_seconds=round(time.time()-started, 1))
np.savez_compressed(f'result_{CASE_NAME}_seed{SEED}.npz', counts=counts, sir=sir_log, commit=commit_log,
                    infected=infected_log, state=state_log, poses=pose_log,
                    initial_conditions=initial_conditions, defence_tick=DEFENSE_TICK,
                    sites_xy=SITES, qualities=np.array(QUALITY))
Path(f'result_{CASE_NAME}_seed{SEED}.json').write_text(json.dumps(result, indent=2))

# The Robotarium always returns log.txt, so the full result is also printed there as a base64 block.
buf = io.BytesIO()
np.savez_compressed(buf, counts=counts, sir=sir_log, commit=commit_log, infected=infected_log, state=state_log,
                    poses=pose_log.astype(np.float16), initial_conditions=initial_conditions,
                    defence_tick=DEFENSE_TICK, sites_xy=SITES, qualities=np.array(QUALITY))
b64 = base64.b64encode(buf.getvalue()).decode()
print(f'BEGIN_RESULT_NPZ_BASE64 {CASE_NAME} seed {SEED} chars {len(b64)}', flush=True)
for i in range(0, len(b64), 4000):
    print(b64[i:i+4000], flush=True)
print('END_RESULT_NPZ_BASE64', flush=True)
print(json.dumps(result, indent=2), flush=True)
print('SUCCESS' if success else 'NO SUCCESS', flush=True)

# Report collisions, boundary violations and actuator errors. The simulator calls this debug() and the
# Robotarium calls it call_at_scripts_end().
end_call = getattr(r, 'call_at_scripts_end', None) or getattr(r, 'debug', None)
if end_call is not None:
    end_call()
