"""One run of 50 simulated GTernal robots in the Robotarium simulator.

The decision and infection rules are the functions of the agent-based model in agent_based/abm.py, called
without changes. This file adds the robot side of the problem. Robots follow unicycle dynamics, barrier
certificates keep them apart, and each robot talks only to the robots within the communication radius.

The arena is enlarged from 3.2 x 2.0 m to 7.16 x 4.47 m so that 50 robots have the same density as 10 robots
on the physical testbed. The site layout and the start region are scaled by the same factor.

In each time step of 0.165 s the infection spreads first. Then the robots update their local statistics, quorum,
shortlist, commitment, recruitment, cross-inhibition and release. Then the robots move for 5 simulator steps.
At the end of the step the stabilization locks are updated.
"""
from __future__ import annotations
import os
for _n in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_n] = '1'
os.environ.setdefault('MPLBACKEND', 'Agg')
import dataclasses, importlib.util, math, random, sys, warnings
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

N, S, M, TICKS, SUBSTEPS = 50, 4, 2, 3000, 5
DENSITY = 10/6.4                      # robots per square meter for 10 robots in the 3.2 x 2.0 m arena
AREA = N/DENSITY
ARENA_H = math.sqrt(AREA/1.6)
ARENA = (1.6*ARENA_H, ARENA_H)        # 7.16 x 4.47 m
SCALE = math.sqrt(N/10)               # linear scale factor from the 10-robot geometry
SHIFT = np.array(ARENA)/2             # the agent-based model places the arena corner at the origin
# The site columns are site 1 (quality 0.99), site 2 (0.94), site 4 (undesired, 0.30) and site 3 (common, 0.60).
BASE_SITES = np.array([[-1.05, .55], [1.05, .55], [1.05, -.55], [-1.05, -.55]])
SITES = BASE_SITES*SCALE
POSE_W, POSE_H = 2.75*SCALE, 1.75*SCALE
CAP = 20                              # desired capacity C_j
BAND_FRAC = 0.1                       # delta_C, which gives the allocation band 18 to 22
K_TARGET = 1.25*N/S
RADIUS = math.sqrt(K_TARGET*AREA/((N-1)*math.pi))   # base radius that config.py rescales to 1.4 m
GAMMA = 6/TICKS                       # base recovery rate that config.py replaces with gamma_I

import arena
arena.apply(*ARENA)                   # must run before rps.robotarium is imported
_spec = importlib.util.spec_from_file_location('abm', ROOT/'agent_based'/'abm.py')
abm = importlib.util.module_from_spec(_spec)
sys.modules['abm'] = abm
_spec.loader.exec_module(abm)
from rps.robotarium import Robotarium
from rps.utilities.controllers import create_si_position_controller
from rps.utilities.transformations import create_si_to_uni_dynamics
from rps.utilities.barrier_certificates import create_uni_barrier_certificate_with_boundary
from rps.utilities.misc import generate_random_poses

DT = Robotarium.TIME_STEP*SUBSTEPS    # 0.165 s per time step
NATIVE_RATIO = abm.Cfg().sir_beta*(1.25*800/30)/abm.Cfg().sir_gamma
DEFAULT_BETA = NATIVE_RATIO*GAMMA/K_TARGET
OFF = dict(mit_info_wI=1., mit_avoid_inf=1., mit_mask_mu=1., mit_eta_repel=0.)


def config(kind, changes=None, beta=None, attacks=('zealot', 'starve'), mit_override=None):
    """Build the configuration. Use kind 'clean' for M0 and 'attacked' for M1 and M2."""
    ch = dict(changes or {})
    radius_factor = ch.pop('radius_factor', 1.)
    qstart = ch.pop('qstart', None)
    qstop = ch.pop('qstop', None)
    case = dict(sir_on=False, sir_init_I=0, attacks=(), attack_frac=0., **OFF)
    if kind != 'clean':
        mit = dict(OFF)
        if mit_override is not None:
            mit.update(mit_override)
        case = dict(sir_on=True, sir_init_I=1, attacks=tuple(attacks), attack_frac=0., **mit)
    cfg = abm.Cfg(N=N, S=S, m=M, T=TICKS, runs=1, arena=ARENA, R=RADIUS*radius_factor,
                  cap_each=CAP, q_desc=(.99, .94, .30, .60), bad_sites=(2,), band_frac=BAND_FRAC,
                  sir_beta=(DEFAULT_BETA if beta is None else float(beta)),
                  sir_gamma=GAMMA, **case)
    if qstart is not None:   # quorum opening and closing thresholds in robots
        assert qstop is not None and 0 <= qstop < qstart
        cfg = dataclasses.replace(
            cfg, Q_start_frac=(qstart-.01)/CAP, Q_stop_frac=0 if qstop == 0 else (qstop-.01)/CAP)
    return dataclasses.replace(cfg, **ch)


def run_one(seed, cfg, record=False):
    """Run one seed and return a summary and the logged data. With record=True the poses and states are kept."""
    np.random.seed(seed)
    random.seed(seed)
    ic = generate_random_poses(cfg.N, spacing=.4, width=POSE_W, height=POSE_H)
    state, sites = abm.init_env(cfg, np.random.default_rng(np.random.SeedSequence([seed, 1])))
    sites['pos'] = SITES + SHIFT
    state['pos'] = ic[:2].T + SHIFT
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    motion_rng = np.random.default_rng(np.random.SeedSequence([seed, 3]))
    r = Robotarium(number_of_robots=cfg.N, initial_conditions=ic, show_figure=False,
                   sim_in_real_time=False, skip_initialization=True)
    si = create_si_position_controller(velocity_magnitude_limit=cfg.step_d/DT)
    s2u = create_si_to_uni_dynamics(angular_velocity_limit=np.pi/2)
    bc = create_uni_barrier_certificate_with_boundary(
        safety_radius=.15, velocity_magnitude_limit=.2, boundary_points=r.BOUNDARIES)
    low = np.floor((1-cfg.band_frac)*sites['C']).astype(int)
    high = np.ceil((1+cfg.band_frac)*sites['C']).astype(int)
    qs, qp = (int(np.ceil(f*cfg.cap_each)) for f in (cfg.Q_start_frac, cfg.Q_stop_frac))
    truth = set(np.argsort(-sites['q'])[:cfg.m])
    low_ctr, high_ctr = np.zeros(S, int), np.zeros(S, int)
    low_locked, high_locked = np.zeros(S, bool), np.zeros(S, bool)
    enable_locks, recent = False, []
    counts, sir = np.zeros((TICKS, S), int), np.zeros((TICKS, 3), int)
    degrees = np.zeros(TICKS)
    poses = np.zeros((TICKS*SUBSTEPS+1, 3, cfg.N)) if record else None
    keys = ('s', 'tau', 'y', 'k', 'r', 'S', 'I', 'R', 'open')
    states = {k: np.zeros((TICKS+1,)+state[k].shape, dtype=state[k].dtype) for k in keys} if record else {}
    for k in states:
        states[k][0] = state[k]
    min_sep = float('inf')
    x = r.get_poses()
    neigh = abm.build_neighbor_lists(state['pos'], cfg.R, cfg.arena)
    for tick in range(TICKS):
        if tick % cfg.nbr_stride == 0:
            neigh = abm.build_neighbor_lists(state['pos'], cfg.R, cfg.arena)
        abm.sir_step(state, neigh, cfg, rng)
        hat_f, supp, c_counts, n_rival, deg, _ = abm.local_stats_from_lists(state, neigh, S, cfg)
        state['open'] = abm.update_open(state['open'], supp, qs, qp)
        omega = abm.shortlist(state, sites, supp, state['open'], cfg.m)
        abm.commit_soft_local(state, sites, omega, rng, low, high, c_counts,
                              low_locked, high_locked, enable_locks, truth, cfg, alpha_c=1.)
        abm.adoption(state, sites, hat_f, cfg.lam, rng, cfg)
        abm.inhibition(state, n_rival, deg, cfg.beta, rng, cfg, truth)
        abm.release_soft_local(state, sites, rng, high, c_counts, low_locked,
                               high_locked, enable_locks, truth, low, cfg)
        state['r'][state['r'] > 0] -= 1
        # Committed robots drive to their site, advocating robots drive to the site they advertise,
        # and uncommitted robots wander.
        comm = state['y'] == 1
        dance = ~comm & (state['s'] > 0)
        idle = ~comm & ~dance
        goals = x[:2].copy()
        goals[:, comm] = (SITES[state['k'][comm]]).T
        goals[:, dance] = (SITES[state['s'][dance]-1]).T
        wander = motion_rng.normal(0., cfg.step_u, (2, cfg.N))/DT
        noise = motion_rng.normal(0., cfg.pos_noise, (2, cfg.N))/DT
        repel = np.zeros((2, cfg.N))
        if cfg.mit_eta_repel > 0:
            # Under the defense, susceptible robots steer away from infected neighbors. Recovered robots are
            # immune and keep their course.
            for i in np.flatnonzero(state['S']):
                for j in neigh[i]:
                    if state['I'][j]:
                        d = x[:2, i]-x[:2, j]
                        repel[:, i] += d/(np.linalg.norm(d)+1e-9)
            repel *= cfg.mit_eta_repel/DT
        vmax = np.where(dance, cfg.step_d, np.where(comm, cfg.step_c, cfg.step_u))/DT
        for sub in range(SUBSTEPS):
            if record:
                poses[tick*SUBSTEPS+sub] = x
            dxi = si(x[:2], goals)
            dxi[:, idle] = wander[:, idle]
            dxi += noise + repel
            dxi *= np.minimum(1., vmax/np.maximum(np.linalg.norm(dxi, axis=0), 1e-12))
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')     # keeps the solver's occasional warnings out of the output
                dxu = bc(s2u(dxi, x), x)
            wheel = np.abs(np.vstack((dxu[0]-r.BASE_LENGTH/2*dxu[1], dxu[0]+r.BASE_LENGTH/2*dxu[1])))
            scale = max(1., float(wheel.max()/(.99*r.MAX_LINEAR_VELOCITY)),
                        float(np.max(np.abs(dxu[0])/vmax)))
            r.set_velocities(np.arange(cfg.N), dxu/scale)
            r.step()
            x = r.get_poses()
            d = np.linalg.norm(x[:2, :, None]-x[:2, None, :], axis=0)
            np.fill_diagonal(d, np.inf)
            min_sep = min(min_sep, float(d.min()))
        state['pos'] = x[:2].T + SHIFT
        counts[tick] = np.bincount(state['k'][state['y'] == 1], minlength=S)
        sir[tick] = [state[k].sum() for k in ('S', 'I', 'R')]
        degrees[tick] = np.mean([len(ns) for ns in
                                 abm.build_neighbor_lists(state['pos'], cfg.R, cfg.arena)])
        if record:
            for k in states:
                states[k][tick+1] = state[k]
        # Stabilization starts once the two most populated sites are the desired sites.
        low_ctr = np.where(counts[tick] >= low+cfg.lock_margin_low, low_ctr+1, 0)
        high_ctr = np.where(counts[tick] >= high-cfg.lock_margin_high, high_ctr+1, 0)
        low_locked, high_locked = low_ctr >= cfg.lock_grace, high_ctr >= cfg.lock_grace
        recent.append(tuple(np.argsort(-counts[tick])[:cfg.m]))
        recent = recent[-cfg.H_stable:]
        if cfg.lock_after_Tstar and len(recent) == cfg.H_stable:
            if all(s == recent[0] for s in recent) and set(recent[0]) == truth:
                enable_locks = True
    r._errors = r._validate(r._errors)
    metric = dict(seed=seed, mean_neighbors=float(degrees.mean()), min_separation_m=min_sep,
                  collisions=r._errors.get('robots_too_close', 0),
                  boundary_violations=r._errors.get('robots_outside_boundaries', 0))
    rec = dict(counts=counts, sir=sir, mean_degree=degrees, initial_poses=ic, sites_xy=SITES,
               qualities=sites['q'], capacity=sites['C'], band_low=low, band_high=high,
               top_sites=np.array(sorted(truth)), dt=DT, control_dt=Robotarium.TIME_STEP)
    if record:
        poses[-1] = x
        rec['poses'] = poses
        rec.update(states)
    return metric, rec
