#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ABM_v5.9_viz_full_pretty.py

Visual updates vs v5.8:
- Plots: each BAD site gets its own dotted mean line (no single bad-mean aggregate).
         Top-m mean lines remain dashed. Others solid. Same thickness for top/bad.
- Animation: site squares use viridis fill for ALL sites.
             BAD sites: thicker red edge (#FF0000).
             TOP-m sites: gold outline (#FCC201). If a site is both, red edge wins.
             Legend shows ○ agent, X infected, Top-m (outline), Bad site (red edge).
- Updated: repulsive motion applies only to susceptible agents.\n- Updated: computes peak infected fraction, final infected fraction, and F_inf=(N-S(T))/N.\n- Everything else (algorithms, metrics) unchanged.
"""

from __future__ import annotations
import argparse, os
from dataclasses import dataclass, replace
from concurrent.futures import ProcessPoolExecutor, as_completed
from tokenize import Special
from typing import Dict, Any, List, Tuple, Iterable
from math import sqrt
import numpy as np
import pandas as pd

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.patheffects as pe

# ---------- Colors ----------
SCARLET       = "#C41E3A"      # infected X fill
SCARLET_EDGE  = "#7F1225"      # infected X edge
BAD_EDGE_RED  = "#FF0000"      # bad-site outline in animation
UNDECIDED_GRAY= "0.75"
EDGES_GRAY    = "0.78"
TOP_GOLD_EDGE = "#FCC201"

# ---------------- Colormap helper ----------------
def get_cmap(name: str):
    try:
        return matplotlib.colormaps.get_cmap(name)
    except Exception:
        try:
            from matplotlib import cm
            return cm.get_cmap(name)
        except Exception:
            return plt.get_cmap(name)

# ---------------- Config ----------------
@dataclass
class Cfg:
    # scale
    N: int = 800 # Number of agents
    S: int = 30  # Number of total sites
    m: int = 10  # Number of top sites to target
    T: int = 2000 # Number of time steps
    runs: int = 10 # Total number of independent runs
    seed0: int = 0 # Base random seed

    # geometry / comms
    arena: Tuple[float, float] = (8.0, 6.0) # Width, Height of arena
    R: float = 0.8 # The sensing range of each agent (R: float = 1 results in 100% success, for this kind of arena size and N))
    nbr_stride: int = 3 # Neighbor list rebuild interval (in time steps)

    # openness thresholds (to create Hysteresis for openness and closure)
    Q_start_frac: float = 0.40 # fraction of capacity to open
    Q_stop_frac: float  = 0.20 # fraction of capacity to close

    # decision dynamics
    lam: float = 0.60  # weighting of social info vs site info (what are usually range for this parameter?)
    beta: float = 0.08 # inhibition strength (what are usually range for this parameter?)

    # capacities & qualities 
    cap_each: int = 50  # capacity of each site; the capacity vector is uniform but can be heterogeneous.
    q_desc: Tuple[float, ...] = (
        0.91, 0.93, 0.94, 0.91, 0.99,
        0.86, 0.78, 0.8, 0.79, 0.92,
        0.30, 0.29, 0.28, 0.27, 0.16,
        0.15, 0.14, 0.13, 0.12, 0.11,
        0.10, 0.09, 0.08, 0.07, 0.06,
        0.10, 0.09, 0.08, 0.07, 0.06
    )
    # Vector to specify quality of each site; length must be S. (Can we do time-varying qualities later?)
    
    
    # soft band fraction
    band_frac: float = 0.50 # fraction for low/high band around capacity, e.g., 0.5 means [50%, 150%] of capacity [25-75] in this work

    # release & refractory
    gamma_release: float = 0.10  # base release probability when over high band (150% of capacity)
    refr_after_release: int = 3  # refractory period after release (in time steps)

    # stability window
    H_stable: int = 12      # number of consecutive steps to check for stability (any references for this value? Or meaningful range?)

    # motion (any referenses for these values? Or meaningful ranges? Typical speeds? and how to scale with arena size?)
    step_d: float = 0.025  # step size when dancing
    step_c: float = 0.020  # step size when committed
    step_u: float = 0.018  # step size when uncommitted
    pos_noise: float = 0.005    # position noise std deviation

    # controller
    lock_after_Tstar: bool = True  # whether to enable locks after Tstar is detected
    lock_margin_low: int = 1     # margin above low band to release low lock
    lock_margin_high: int = 1    # margin below high band to release high lock
    lock_grace: int = 3     # number of consecutive steps above/below margin to trigger lock/unlock
    core_size: int = 3       # size of core group for lock overrides
    force_release_high: float = 0.35 # min release probability when high lock is on
    kappa_admit: float = 0.9        # scaling factor for admit probability
    kappa_release: float = 0.6      # scaling factor for release probability
    bias_reassign_to_under: float = 2.0     # bias to reassign to under-capacity sites
    plots: bool = False          # whether to generate plots

    # SIR (Susceptible-Infected-Recovered) model parameters
    sir_on: bool = True
    sir_beta: float = 0.002 # Transmission rate (homogeneous)
    sir_gamma: float = 0.001 # Recovery rate    (homogeneous)
    sir_init_I: int = 1   # Initial number of infected agents

    # attacks
    attacks: Tuple[str, ...] = tuple() # e.g., ("zealot", "starve", "cluster")
    attack_frac: float = 0.0    # Fraction of attackers (for "zealot" and "starve" attacks)
    bad_sites: Tuple[int, ...] = (13,) # Indices of bad sites (0-based)
    zealot_tau_mult: float = 3.0  # Multiplier for zealot dance duration
    cluster_step: float = 0.0   # Clustering step size (for "cluster" attack)

    # sustained window threshold
    sustain_L: int = 50     # Length of sustained window for some metrics (check what references use for this value?)

    # distributed mitigations (check what three mitigation factors we chose/select: the lower the value, the stronger the mitigation for the first three parameters)
    mit_info_wI: float = 1.0  # Weighting factor for infected dancers in social info 
    mit_avoid_inf: float = 1.0  # Avoidance factor for infected dancers
    mit_mask_mu: float = 1.0  # Effectiveness of mask-wearing
    mit_eta_repel: float = 0.0  # Repulsion strength for mitigation (the higher the value, the stronger the repulsion)

    # Animation / IO  options
    animate: bool = False      # whether to generate animation
    anim_interval: int = 40    # interval between frames in milliseconds
    anim_fps: int = 25         # frames per second for animation
    anim_dpi: int = 140        # dots per inch for animation
    anim_writer: str = "ffmpeg" # writer to use for animation
    outdir: str = ".data/figs"  # output directory for figures and animations
    # Pretty visuals toggle
    pretty: bool = True

# ---------------- Neighbor grid utils ----------------
def _cell_coords(pos: np.ndarray, arena: Tuple[float, float], cell: float) -> Tuple[np.ndarray, int, int]:
    W, H = arena                                # width, height
    nx = max(1, int(np.ceil(W / cell)))
    ny = max(1, int(np.ceil(H / cell)))
    x = np.clip((pos[:, 0] / cell).astype(int), 0, nx - 1)
    y = np.clip((pos[:, 1] / cell).astype(int), 0, ny - 1)
    return np.stack([x, y], axis=1), nx, ny

# Build neighbor lists using cell lists method
def build_neighbor_lists(pos: np.ndarray, R: float, arena: Tuple[float, float]) -> List[List[int]]:
    N = pos.shape[0]
    cell = max(R, 1e-6)
    rc2 = R * R 
    coords, nx, ny = _cell_coords(pos, arena, cell)
    buckets: Dict[Tuple[int,int], List[int]] = {}
    for i, (cx, cy) in enumerate(coords):
        buckets.setdefault((cx, cy), []).append(i)
    neigh: List[List[int]] = [[] for _ in range(N)]
    OFF = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,0),(0,1),(1,-1),(1,0),(1,1)]
    for i, (cx, cy) in enumerate(coords):
        pi = pos[i]
        cand: List[int] = []
        for dx, dy in OFF:
            cx2, cy2 = cx + dx, cy + dy
            if 0 <= cx2 < nx and 0 <= cy2 < ny:
                cand.extend(buckets.get((cx2, cy2), []))
        cand = [j for j in cand if j != i and ((pos[j] - pi) @ (pos[j] - pi)) <= rc2]
        neigh[i] = cand
    return neigh

# ---------------- Dynamics core ----------------
def D_of_q(qj: float) -> int:
    return max(1, int(round(6 + 8 * qj)))    # We use a linear function to map the quality to dance duration: D(q_j) = 6 + 8*q_j. (Any references for this function/formula? Sensitivity analysis? Performance analysis?)

def attacker_mask(state, cfg: Cfg) -> np.ndarray:
    if cfg.sir_on:
        return state["I"].astype(bool)
    return state["is_attacker"].astype(bool)

def init_env(cfg: Cfg, rng: np.random.Generator):     # The whole environment initialization function
    
    # 1. Basic sizes and site qualities   
    S, N = cfg.S, cfg.N                               # Number of sites S and number of agents N
    q = np.array(cfg.q_desc[:S], dtype=float)         # quality of each site (length S)
    C = np.full(S, cfg.cap_each, dtype=int)           # capacity of each site (homogeneous here; but can be heterogeneous)
    
    # 2. Site choice prior distribution
    pi = 0.01 + 0.01 * (q / q.max()); pi = pi / pi.sum() # Used as a prior choice distribution for agents when they need to pick a site “at random”, slightly biased toward higher-quality sites
    
    # 3. Initial positions and agents
    site_pos = rng.uniform([0.2, 0.2], np.array(cfg.arena) - [0.2, 0.2], size=(S, 2)) # Random positions for each site.  Margin of 0.2 to avoid being too close to the arena edge.
    pos = rng.uniform([0, 0], cfg.arena, size=(N, 2)) # Random positions for each agent.  
    
    # 4. Agent state arrays
    s   = np.zeros(N, dtype=int)                      # dance label (site index + 1; 0 means not dancing)
    tau = np.zeros(N, dtype=int)                      # dance duration remaining                            
    y   = np.zeros(N, dtype=int)                      # commitment flag (0 = uncommitted, 1 = committed)  
    k   = -np.ones(N, dtype=int)                      # committed site index (-1 means uncommitted, 2 means committed to site 2, etc.)      
    r   = np.zeros(N, dtype=int)                      # refractory period remaining  
    open_flag = np.zeros((N, S), dtype=bool)          # site openness flags for each agent (N x S array of booleans); open_flag[i,j]: whether site j is open for agent i; initially all False
    state = dict(pos=pos, s=s, tau=tau, y=y, k=k, r=r, open=open_flag) # The main state dictionary for the simulation
    sites = dict(pos=site_pos, q=q, C=C, pi=pi) # The main site dictionary for the simulation (pi-discovery rates)

    # 5. Bad sites and each agent’s attack target
    bads = np.array([b % S for b in (cfg.bad_sites if len(cfg.bad_sites) > 0 else (S-1,))], dtype=int)
    choices = rng.integers(0, len(bads), size=N)  # For each agent, pick a random index within the range of the number of bad sites
    state["j_bad_target"] = bads[choices]         # For each agent, assign the bad site index corresponding to the randomly chosen index.  We set it in init_env, so each attacker has a specific bad site it wants everyone to adopt.

    # 6. Initial attacker flags
    if cfg.sir_on:                           
        state["is_attacker"] = np.zeros(N, dtype=bool)    # If SIR is on, “attackers” will be those infected agents later
    else:
        is_att = rng.random(N) < max(0.0, min(1.0, cfg.attack_frac))
        state["is_attacker"] = is_att.astype(bool)        # If SIR is off, then a fraction of agents are attackers from the start (defined by cfg.attack_frac)

    
    # 7. SIR spreading dynamics
    state["S"] = np.ones(N, dtype=bool)  # All agents start as Susceptible
    state["I"] = np.zeros(N, dtype=bool) 
    state["R"] = np.zeros(N, dtype=bool)
    
    # Set the number of the initial infected agents, randomly chose from all N agents, replace=False aviods duplicate selections
    if cfg.sir_on and cfg.sir_init_I > 0:
        idx = rng.choice(N, size=min(cfg.sir_init_I, N), replace=False)
        state["S"][idx] = False
        state["I"][idx] = True

    return state, sites


# Define local statistics from neighbor lists
# State: dict with keys "s", "y", "k", "I", and so on
# neigh_lists: list of neighbor indices. Outer list: per agent; inner list: neighbor indicer
# S: number of sites
# cfg: configuration object 

def local_stats_from_lists(state, neigh_lists: List[List[int]], S: int, cfg: Cfg):
    
    # 1. read predefined objectives
    N = len(neigh_lists)
    I_mask = state["I"]
    s, y, k = state["s"], state["y"], state["k"]  # Again, s is the dance lablel; y is commitment flag; k is committed site index
    
    # 2. Allocate output arrays
    deg = np.array([len(neigh_lists[i]) for i in range(N)], dtype=int) # degree of each agent (number of neighbors)
    d_counts_w = np.zeros((N, S), dtype=float)                         # d_counts_w[i, j] weighted count of dancers for site j+1, where infected neighbors may count less (or more) depending on wI. 
    d_counts_int = np.zeros((N, S), dtype=int)                         # d_counts_int[i, j] number of neighboring dancers for site j+1 (weighted count).
    c_counts = np.zeros((N, S), dtype=int)                             # c_counts[i, j] number of committed neighbors for site j+1
    total_dancers_int = np.zeros(N, dtype=int)                         # total_dancers_int[i]   total number of neighboring dancers (weighted count) for any site i        
    seen_I = np.zeros(N, dtype=bool)                                   # seen_I[i]: True if agent i sees at least one infected neighbor among its neighbors

    wI = float(cfg.mit_info_wI)                                        # wI is the information weighting factor for infected neighbors

    # 3. First loop over neighbors: counts and infection visibility
    for i in range(N):                                                 # Outer loop over each agent
        for jdx in neigh_lists[i]:                                     # Inner loop over each neighbor of agent i
            if I_mask[jdx]:
                seen_I[i] = True
            sj = s[jdx]                                                # dance lablel of neighbor jdx, jdx is dancing for s[jdx] in {0, N} sites
            if sj > 0:                                                 # neighbor is dancing for site number sj-1 (starting from 0 in python)
                d_counts_int[i, sj-1] += 1                             # increment the integer dancer count for site sj-1   
                total_dancers_int[i] += 1                              # increment total dancer count for agent i
                d_counts_w[i, sj-1] += (wI if I_mask[jdx] and wI < 1.0 else 1.0) # (down-weight infected information how strong this information is? Is it usefull based on our settings?)
            if y[jdx] == 1 and k[jdx] >= 0:                            # committed flag of the neighbor jdx is on (=1), and commiited to a valid site {>0} (why we need both? Check)
                c_counts[i, k[jdx]] += 1                               # Then, add 1 to the count of neighbors of agent i that are actively committed to site k[jdx]

    supp = d_counts_int + c_counts                                    # supp[i, j] = total “support” for site j in the neighbor list of agent i: dancers plus committed neighbors.
    
    
    # 4. Effective degree, discounting infected neighbors (when we have defence mechanisms on)
    deg_eff = np.zeros(N, dtype=float)                                # Initialize effective degree. Which is different from the true degree (due to defence mechanisms) 
    for i in range(N):
        if deg[i] == 0:
            deg_eff[i] = 0.0                                          # number of infected neighbors of
            continue
        nI = sum(1 for jdx in neigh_lists[i] if I_mask[jdx])          # 
        deg_eff[i] = float(deg[i] - (1.0 - wI) * nI) if wI < 1.0 else float(deg[i])  # infected neighbors contribute less reliable information, so the denominator should not fully count them; scaled by WI
                                                                                     # Example: deg = 10, nI = 2, wI = 0.5 → deg_eff = 10 − 0.5*2 = 9
        
        if deg_eff[i] <= 1e-9: 
            deg_eff[i] = 1.0                                                         # Avoid division by zero or tiny numbers later

    # 5. Compute local estimated social info hat_f: weighted fractions of dancers per site
    hat_f = np.zeros_like(d_counts_w, dtype=float)   # hat_f[i, j]  is the fraction of neighbors of agent i that dance for site j, weighted by wI
    nz = deg_eff > 0                                 # For agents with deg_eff[i] > 0
    hat_f[nz, :] = (d_counts_w[nz, :].T / deg_eff[nz]).T  #  This is the “local estimated frequency” of support for each option, like the \hat{f}_j terms in the collective decision equations, but adjusted for infection.
                                                          # fraction of (weighted) neighbors of agent i that dance for site j. check if math maches with paper definition
    
    # Number of rival dancers for each site in each agent's neighborhood
    n_rival = np.zeros((N, S), dtype=int)        
    for i in range(N):
        if deg[i] == 0: continue
        n_rival[i, :] = total_dancers_int[i] - d_counts_int[i, :]  # n_rival[i, j] = total dancers around i − dancers for site j; Interpretation: For agent i, if it currently supports site j, how many rival dancers support other sites.

    return hat_f, supp, c_counts, n_rival, deg, seen_I 

# ---------------- Open/close sites under hysteresis ----------------
# open_flag: current boolean array (e.g. shape (N, S)), True if “open” for that agent/site, False if “closed”.
# supp: same shape as open_flag, some support or “signal strength” value (like number of supporters).
# Qs: start / open threshold (upper threshold) for all sites.
# Qp: stop / close threshold (lower threshold) for all sites.
# takes the current support and previous open/closed state, and applies turn on if support is high enough, turn off if it’s low enough, otherwise keep the current state.
def update_open(open_flag, supp, Qs, Qp):   # when the support crosses the thresholds, we update the open_flag accordingly. One site is open only if its support is >= Qs; closed if <= Qp; otherwise remains unchanged.
    start = supp >= Qs
    stop  = supp <= Qp                      # Qs and Qp define a hysteresis band. This avoids rapid flip-flopping near a single threshold.
    return np.where(start, True, np.where(stop, False, open_flag))


# Shortlisting: pick top candidate sites per agent
# supp: support matrix, shape (N, S)
# open_flag: boolean matrix, shape (N, S)
# how many top sites to keep in the shortlist per agent (homogeneous across agents in this simulation)

def shortlist(state, sites, supp, open_flag, m):
    N, S = state["pos"].shape[0], sites["q"].shape[0]
    omega = []                                        # will collect the shortlist for each agent. omega[i] will be a NumPy array of site indices for agent i
    for i in range(N):
        idx = np.flatnonzero(open_flag[i])            
                                                      # idx is indices of sites that are currently open for agent i
                                                      # np.flatnonzero(open_flag[i]) returns indices where open_flag[i, j] is True. 
        if idx.size == 0:
            omega.append(np.array([], dtype=int)); continue
        scores = np.stack([sites["q"][idx], supp[i, idx], -idx], axis=1)  # Build scores for open sites (quality of the site q_i, supporters of the site supp_i, negative index for tie-breaking)
        order = np.lexsort((scores[:, 2], -scores[:, 1], -scores[:, 0]))  # Sort by (quality, support, index) with priorities; larger quality becomes smaller negative, so sorts descending by quality
        omega.append(idx[order][:m])  # idx contains the actual site indices of the open sites; order tells in which order to select them; reorders the sites by the sorted order, takes the first m of those
    return omega

# ---------------- SIR step ----------------
# state: dict with keys "S", "I", "R", each a boolean array of shape (N,)
# neigh_lists: list of neighbor indices. Outer list: per agent; inner list: neighbor indices
# cfg: configuration object with SIR parameters. sir_on, sir_beta, sir_gamma, mit_avoid_inf, mit_mask_mu
# rng: random generator.

def sir_step(state, neigh_lists: List[List[int]], cfg: Cfg, rng):
    
    # 1. check if SIR is enabled
    if not cfg.sir_on:
        return                # If SIR is not enabled, do nothing and return immediately.
    
    # 2. Copy current S, I, R states if SIR is enabled
    S_mask = state["S"].copy()  # use copy so we update local copies and only write back at the end. We avoid using updated states in the same step.
    I_mask = state["I"].copy()  
    R_mask = state["R"].copy()  
    
    # 3. Set up infection bookkeeping and parameters
    to_infect = np.zeros(state["S"].shape[0], dtype=bool)  # to_infect[i] will be set True if susceptible agent i becomes infected this step.
    beta = cfg.sir_beta                                    # Transmission rate    
    alpha_avoid = float(cfg.mit_avoid_inf)                 # mitigation factor for avoidance (reduces effective contacts).
    mu_mask = float(cfg.mit_mask_mu)                       # mitigation factor for masking (reduces infection probability per contact).

    # 4. Loop over susceptible agents to determine new infections

    for i in range(state["S"].shape[0]):                   # Loop over each agent i
        if not S_mask[i]:                                  # Skip if the agent is not susceptible (already infected or recovered)
            continue
        
        k_inf = 0                                          # k_inf: number of infected neighbors of agent i             
        for j in neigh_lists[i]:                           # Count number of infected neighbors of agent i
            if I_mask[j]:
                k_inf += 1                                
        if k_inf <= 0:
            continue
        k_eff = alpha_avoid * k_inf                        # Effective number of infectious contacts (alpha_avoid \in (0,1])
        beta_eff = beta * (mu_mask if k_inf > 0 else 1.0)  # masking reduces infection probability per contact
        p_inf = 1.0 - (1.0 - beta_eff) ** k_eff            # Probability not infected by any of k_eff contacts = (1.0 - beta_eff) ^ k_eff; so probability infected = 1 - (1 - beta_eff) ^ k_eff
        if rng.random() < p_inf:
            to_infect[i] = True
    
    # 5. Recovery process 
    gamma = cfg.sir_gamma                                   # per-step recovery probability for infected agents.
    to_recover = np.zeros(state["S"].shape[0], dtype=bool)  # to_recover[i] will be set True if infected agent i recovers this step.
    if gamma > 0:                                           
        rec_draw = rng.random(state["S"].shape[0])
        to_recover = (I_mask) & (rec_draw < gamma)          # So each infected agent recovers with independent probability gamma

    # 6. Update state masks based on infections and recoveries (SIR model)
    # For agents marked to be infected, they stop being susceptible and become infected.
    S_mask[to_infect] = False
    I_mask[to_infect] = True
    
    # For agents marked to recover, they stop being infected and become recovered.
    I_mask[to_recover] = False
    R_mask[to_recover] = True
    
    # Update the state dictionary so the rest of the simulation sees the new SIR states.
    state["S"] = S_mask
    state["I"] = I_mask
    state["R"] = R_mask

# Define bee-based adoption dynamics (Core of the collective decision-making)
# 1. Entry and mode check for zealot attacks
def adoption(state, sites, hat_f, lam, rng, cfg: Cfg):
    if "zealot" in cfg.attacks:                         # cfg.attacks is a list of attack modes. This block only runs if the attack mode "zealot" is active.
        is_att = attacker_mask(state, cfg)              # SIR-on: infected = attacker; SIR-off: explicit state["is_attacker"]
        jb = state["j_bad_target"]                      # jb[i] = the index of the “bad site”. We set it in init_env, so each attacker has a specific bad site it wants everyone to adopt.
        zeal = is_att & (state["y"] == 0) & (state["s"] == 0) & (state["r"] == 0) & (jb >= 0)  # zeal[i] is True iff agent i is an attacker, currently uncommitted (s=0), in base internal mode (y=0, r=0 (refractory index)), and has a valid bad site.
        if np.any(zeal):                                # Check if there is at least one such agent.
            jsel = jb[zeal]                             # jsel is a 1D array; length = number of zealot agents.
            state["s"][zeal]   = jsel + 1               # Those attackers start dancing explicitly for their bad target site. his is exactly “zealot” behavior: they evangelize the bad site. 
            
            # Set their dance duration tau based on site quality (but scaled). sites["q"] is the quality vector q_j
            base_tau = np.array([D_of_q(float(sites["q"][j])) for j in jsel], dtype=int)   # base_tau * cfg.zealot_tau_mult increases the dance duration for zealots relative to normal agents.
            state["tau"][zeal] = (base_tau * cfg.zealot_tau_mult).astype(int)  # Zealot attackers dance longer for their bad site than normal scouts, making their signal stronger and more persistent.
# When the “zealot” attack mode is active, this block 1) Finds agents that are attackers, currently uncommitted (no dance, base internal state), 
# with a predefined bad target site. 2) Makes them start dancing for their bad target site. 3)  Sets their dance duration tau based on site quality q_j, but scaled up by zealot_tau_mult, making them more stubborn/strong.
# Conceptually:
# 1. In the bee analogy: these are unshakable scouts who always return promoting a specific “bad” site and dance for longer than a normal bee.
# 2. In the defense / adversarial context: these are malicious agents injecting a strong, persistent signal into the distributed decision process.
    
    
    mask = (state["y"] == 0) & (state["s"] == 0) & (state["r"] == 0) # Who is allowed to adopt now? 
    # The agent is in the baseline internal mode. The agent is not currently dancing for any site.The agent is not in a refractory period. 
    idxs = np.flatnonzero(mask)   # A list of agent indices i where mask[i] is True.
    if idxs.size == 0:
        return
    # For each eligible agent i, 
    for i in idxs:                          
        base = (1 - lam) * sites["pi"] + lam * hat_f[i]  # The bee collective decision-making dynamics!!!!! Weighted combination of prior probabilities and observed frequencies for agent i. A convex combination adoption rule.
        tot = base.sum()                  
        if tot <= 0:
            continue
        base = base / tot                                # This normalizes the probabilities so they sum to 1. It is slightly different from the original paper, where they do not have normalization. So no adoption probability = 1- sum. 
        
        # A manual sampling from a categorical distribution via the cumulative distribution functio
        u = rng.random(); cum = 0.0; chosen = -1         # Sampling a site from the distribution
        for j, p in enumerate(base):
            cum += p
            if u < cum: chosen = j; break
            
        # Setting the dance state and duration   
        if chosen >= 0:                         
            state["s"][i]   = chosen + 1                # s = j+1 means “dancing for site j” because of the 1 based encoding
            state["tau"][i] = D_of_q(float(sites["q"][chosen]))  #  dance duration for agent i based on the quality of the chosen site, as we defined before
 
 
# “stop dancing because of rivals” part of the bee dynamics 
# Inputs
# state: agent state dict (s, tau, r, etc.).
# n_rival: array (N, S) where n_rival[i, j] = number of rival dancers around agent i for site j.
# deg: array (N,) degrees (deg[i] = number of neighbors of agent i).
# beta: float, inhibition parameter controlling the probability of stopping dancing.
# rng: random number generator.
# cfg: config (for attack mode).
# good_set: set of indices representing good sites.
def inhibition(state, n_rival, deg, beta, rng, cfg: Cfg, good_set: set[int]):
    dancers = np.flatnonzero((state["s"] > 0) & (state["y"] == 0))              # Find all current dancers (non-refractory, based on y=0, i.e., not committed). Dancers is a 1D array of agent IDs who are actively dancing and eligible for inhibition
    is_att_dyn = attacker_mask(state, cfg) if "zealot" in cfg.attacks else None # protect zealot/attacker dancers from being inhibited by rivals
    for i in dancers:                       # agent index
        j = state["s"][i] - 1               # state["s"][i] = j+1 where j is the site index. So the equation recovers the site index (0-based) that agent i is dancing for.
        if state["tau"][i] > 0:             # Each dancer i has a remaining dance duration tau[i], If it is still positive, decrement it by 1
            state["tau"][i] -= 1            
        if state["tau"][i] == 0:
            state["s"][i] = 0
            continue
        if is_att_dyn is not None and is_att_dyn[i]:  # Skip inhibition for dynamic attackers (zealots etc.); That means zealot/attacker dancers are immune to rival-driven inhibition
            continue
        
        rivals = int(n_rival[i, j])                  # Number of rival dancers around agent i for site j (neighbors)
        if deg[i] > 0 and rivals > 0:                # Only consider inhibition if agent i has neighbors and there are rival dancers around
            frac = rivals / max(1, int(deg[i]))      # Fraction of neighbors that are rivals
            beta_eff = np.clip(beta * (0.5 + frac), 0.01, 0.9)  # effective per-rival inhibition probability scale, increasing with rival pressure and bounded
            p_stop = 1 - (1 - beta_eff) ** rivals               # Probability of stopping dancing due to rival inhibition;Probability that at least one succeeds (you are inhibited)
            
            # Stochastic inhibition event
            if rng.random() < p_stop:
                state["s"][i] = 0                   # Agent stops dancing for the site immediately
                state["tau"][i] = 0                 # No remaining dance time
                state["r"][i] = max(state["r"][i], 2)       # Set refractory counter r[i] to at least 2 time steps
                                                            # So inhibition not only stops the current dance but also makes the agent temporarily less likely to re-engage, mirroring the idea of “give up and rest after being strongly contradicted.”

def motion(state, sites, cfg: Cfg, rng, neigh_lists: List[List[int]]):
    pos = state["pos"]                                  # state["pos"] is an (N, 2) array of agent positions (x, y)
    # 1. Movers: dancing scouts (y==0, s>0)
    dm = (state["y"] == 0) & (state["s"] > 0)           # dm selects dancing movers (scouts that are actively promoting a site)
    if dm.any():
        j = state["s"][dm] - 1                          # Convert site indices from 1-based to 0-based for indexing
        vec = sites["pos"][j] - pos[dm]                 # Compute vector from agent position to its target site position
        nn = np.linalg.norm(vec, axis=1, keepdims=True) + 1e-9         # nn is the Euclidean norm (distance to the site) for each dancer
        pos[dm] += cfg.step_d * vec / nn                               # Normalize vec / nn to get a unit direction vector toward the site. Multiply by cfg.step_d, step size for dancers. agents move a short step toward their site. dancing agents move deterministically toward their chosen site, with step size step_d
                                                                       # we use bee-inspired decision dynamics, and agents that support a site move toward it in space
    # 2. Movers: committed followers (y==1) (committed agents (y==1) move toward their assigned site using their k site index.)
    cm = (state["y"] == 1)                                              
    if cm.any():
        j = state["k"][cm]                              # k[i] is the site index agent i is committed to. So for committed agents, we get their site index directly.
        vec = sites["pos"][j] - pos[cm]                 # Vector from each committed agent to its target site. 
        nn = np.linalg.norm(vec, axis=1, keepdims=True) + 1e-9
        pos[cm] += cfg.step_c * vec / nn                # Committed agents move toward their site with step size step_c
    
    # 3. Uncommitted wanderers (y==0, s==0). Uncommitted agents wander randomly with noise scale step_u.
    um = (state["y"] == 0) & (state["s"] == 0)               
    pos[um] += rng.normal(0.0, cfg.step_u, size=pos[um].shape)  # A Gaussian distribution with mean 0 and standard deviation step_u for random movement

    # 4. Infection repulsion (susceptible agents avoid infected neighbors)
    if cfg.mit_eta_repel > 0.0:
        S_mask = state["S"]
        I_mask = state["I"]
        eta = float(cfg.mit_eta_repel)
        idx_s = np.flatnonzero(S_mask)

        # Susceptible agents move away from infected neighbors to reduce exposure.
        # Recovered agents do not repel because they cannot be reinfected in the SIR model.
        for i in idx_s:
            repel = np.zeros(2, dtype=float)
            for j in neigh_lists[i]:
                if I_mask[j]:
                    v = pos[i] - pos[j]
                    n = np.linalg.norm(v) + 1e-9
                    repel += v / n
            if repel.any():
                pos[i] += eta * repel

    # 5. Global position noise
    pos += rng.normal(0.0, cfg.pos_noise, size=pos.shape)   # Add Gaussian noise to all agent positions. # pos.shape is (N, 2), so each agent gets a little random perturbation
    
    # 6. Keep agents inside the arena
    pos[:] = np.clip(pos, [0, 0], np.array(cfg.arena))      # Clip positions to stay within the arena boundaries. Agents cannot leave the box, they bounce at the borders via clipping.
    state["pos"] = pos                                      # stores updated positions in the state dict.


# Soft, capacity-aware local commitment with locks
def commit_soft_local(state, sites, omega, rng,                         # state: agent state. We will use y, k, s, tau.
                      band_low: np.ndarray, band_high: np.ndarray,      # lower and upper soft capacity band for site j. “target occupancy interval” for that site.
                      c_counts: np.ndarray,                             # c_counts[i, j]: for agent i, how many neighbors are committed to site j
                      low_locked: np.ndarray, high_locked: np.ndarray,  # low_locked[j], high_locked[j]: lock flags for site j. low_locked[j] means “this site has already reached or passed its low band and might be protected from losing agents”. high_locked[j] means “this site is considered full or above high band”.
                      enable_locks: bool,                               # enable_locks: whether to respect those locks.
                      S_quality_set: set | None,                        # S_quality_set: optional set of “good quality” sites. Used to bias toward high quality under filled sites.
                      cfg: Cfg,                                         # cfg: parameters including kappa_admit, bias_reassign_to_under, core_size.
                      alpha_c: float = 1.0):                            # alpha_c: exponent that controls how sharply the probability decays in the band.
    
    # 1. Randomize agent update order. This avoids systematic bias. We do commitments in a random sequence
    N = state["pos"].shape[0]                                           # N is the number of agents
    order = np.arange(N); rng.shuffle(order)                            # order is a random permutation of 0..N minus 1
    
    # 2. Loop over agents in random order
    for i in order:                                                     # For each agent i
        if state["y"][i] == 1 or state["r"][i] > 0:                     # If y[i] == 1, the agent is already committed. Skip. Or, if r[i] > 0, the agent is in a refractory period. Skip.
            continue
    
    # 3. Loop over that agent’s shortlist of candidate sites            # Inside this inner loop we decide whether to commit agent i to site j.
        for j in omega[i]:
            # 4. Local committed count and capacity band
            cj_loc = int(c_counts[i, j])                                # It is local to agent i and only counts its neighbors who are committed to site j
            C_low, C_high = band_low[j], band_high[j]                   # capacity band for site j
            
            # 5. Locks: global “stop or restrict” flags                 # So roughly, high_locked blocks additional commit when site is too full. low_locked can block extra commit when the site has already achieved its safe lower bound
            if enable_locks and high_locked[j]:                         # If high locks are enabled and site j is high locked, skip this site entirely. If Site j is already above its high band, do not admit new agents here.
                continue
            if enable_locks and low_locked[j] and cj_loc >= C_low:      # If low locks are enabled and site j is low locked and the local count is at least the low band, skip this site.
                continue
            
            # 6. Base commitment probability p, depending on local occupancy
            if cj_loc < C_low:
                p = 1.0
            # If we are between low and high, commitment probability decays as the site becomes more filled (local)
            elif cj_loc < C_high:
                width = max(1, (C_high - C_low))                       # width is the band width
                p = ((C_high - cj_loc) / width) ** alpha_c             # which decreases linearly from 1 at cj_loc = C_low to 0 at cj_loc = C_high
            else:
                continue
            
            # 7. Extra boost if site is under filled
            deficit = max(0, C_low - cj_loc)                           # how far below the low band
            p *= (1.0 + cfg.kappa_admit * (deficit / max(1, C_low)))   # Then we mutiply p by a factor that increases with the deficit (1+k_addmit \times \frac{deficit}{max(1, C_low)}). cfg.kappa_admit controls how strongly we boost probability for under filled sites
            
            # 8. Extra bias for high quality under filled sites
            if (S_quality_set is not None) and (j in S_quality_set) and (cj_loc < C_low):           # S_quality_set is provided and site j is in it (so j is a “good” site), and it is under filled locally (cj_loc < C_low)
                p *= cfg.bias_reassign_to_under                                                     # Then we multiply p by a factor bias_reassign_to_under that increases with the deficit 
            
            # 9. Override for low lock when we want a core
            # For low locked sites, we want at least a core group of size core_size (or at least up to C_low) to remain or be created
            if enable_locks and low_locked[j] and cj_loc < max(C_low, cfg.core_size):
                p = max(p, 0.6)                                                         # at least 0.6
           
            # If locks are enabled,
            #and site j is low-locked (we care about stabilizing it),
            #and from agent i’s local view, site j still has fewer than max(C_low, cfg.core_size) committed neighbors,
            #then do something special to p.
            
            # 10. Final stochastic commitment decision, where p is the commitment probability for agent i to site j that we computed from the previous step
            if rng.random() < p:
                state["y"][i] = 1; state["k"][i] = j; state["s"][i] = 0; state["tau"][i] = 0    # Commit agent i to site j with probability p, under band position (C_low, C_high), quality bais, and lock corrections.
                break
            # Biased based on omega[i], which is ordered based on the quality of the sites

# Release function for soft locks, which is the mirror of the commit function for soft locks
# Soft, capacity-aware local release of committed agents, with special behavior for attacks and quality-biased reassignment.
def release_soft_local(state, sites, rng,                                   # agent state (y, k, r, etc.).
                       band_high: np.ndarray,                               # high capacity band for site j.
                       c_counts: np.ndarray,                                # local committed neighbor count for agent i and site j (same as before).
                       low_locked: np.ndarray, high_locked: np.ndarray,     # low_locked, high_locked, enable_locks: lock mechanisms.
                       enable_locks: bool,
                       S_quality_set: set | None,                           # S_quality_set: set of “good” / high-quality sites.
                       band_low: np.ndarray,                                # band_low[j]: low capacity band (used in reassignment).
                       cfg: Cfg):                                           # cfg: parameters including gamma_release, kappa_release, refr_after_release, force_release_high, etc.
    
    # 1. Choose committed agents in random order
    committed_idx = np.flatnonzero(state["y"] == 1)    # state["y"] == 1 agents that are committed to some site. So, committed_idx gives indices of all committed agents
    rng.shuffle(committed_idx)                         # randomize the order to avoid update bias
    
    # 2. Loop over each committed agent
    for i in committed_idx:                            # i is the index of a committed agent
        j = state["k"][i]                              # j = state["k"][i]: the site index the agent is committed to.
        if j < 0:
            continue
        
        # 3. Special “starve” attacker behavior (an adversarial mechanism: starve good sites of committed agents.)
        # In “starve” mode, attacker agents deliberately drop commitment to good sites, making those sites lose supporters. 
        # They also go refractory so they don’t immediately re-commit.
        if "starve" in cfg.attacks and attacker_mask(state, cfg)[i]:    # If "starve" is in cfg.attacks and agent i is an attacker (attacker_mask(state, cfg)[i] is True)
            if j in S_quality_set:                                      # and the site j is in S_quality_set (so j is a good site)
                state["y"][i] = 0; state["k"][i] = -1; state["r"][i] = max(state["r"][i], cfg.refr_after_release)  # then we release the agent from the site and set a refractory period; put it into refractory (cooldown) for at least refr_after_release steps.
                continue                                                # skip the rest of the loop for this agent  
        
        # 4. Local committed count and “excess” over band_high
        cj_loc = int(c_counts[i, j])                                    # number of neighbors of agent i that are committed to site j ()
        excess = cj_loc - band_high[j]                                  # number of excess committed agents over the high capacity band for site j (local)
        p_rel = 0.0
        
        # 5. Base release probability if over the high band                 # gamma_release gives baseline release rate.
        if excess > 0:                                                  # if higher than the high capacity band for site j (local)
            p_rel = cfg.gamma_release * min(1.0, excess / max(1, band_high[j]))   #  excess / band_high[j] is how much above the band we are, as a fraction. So we increase the release probability proportionally.
        
        # 6. Extra boost based on “surplus”                               # extra scale to p_rel. kappa_release gives how strongly we react to extra surplus.
        surplus = max(0, cj_loc - band_high[j])                        # Given the base probability from gamma_release, amplify it more when we are far above the high band
        p_rel *= (1.0 + cfg.kappa_release * (surplus / max(1, band_high[j])))   # The more locally overcrowded site j looks, the stronger the pressure for agent i to drop its commitment.
        
        
        # 7. Forced release when high lock is on
        if enable_locks and high_locked[j]:                             # high_locked[j] is True means overfill)
            p_rel = max(p_rel, cfg.force_release_high)                  # For high-locked sites (overfull), we will strongly encourage releases so the site can shed some load.
        
        # 8. Stochastic release event. For overcrowded sites, each committed agent has some probability per step to drop their commitment and go back to an uncommitted, refractory state.
        if rng.random() < p_rel:                                        # Draw U ∼ Uniform(0,1).
            state["y"][i] = 0; state["k"][i] = -1; state["r"][i] = max(state["r"][i], cfg.refr_after_release)
            
            # 9. Optional reassignment to underfilled good sites
            if (S_quality_set is not None):
                candidates = [jq for jq in S_quality_set if int(c_counts[i, jq]) < int(band_low[jq])]  # From my local neighborhood view, site jq has fewer committed agents than its low band. It is underfilled. Collect all such good sites as candidates
                if candidates:
                    jq = min(candidates, key=lambda jj: int(c_counts[i, jj]))                       # Choose the underfilled good site with the fewest committed agents locally. jq is the local-most-underfilled high-quality site from this agent’s perspective
                    if rng.random() < 0.6:
                        state["y"][i] = 1; state["k"][i] = jq; state["s"][i] = 0; state["tau"][i] = 0  # Among good sites that are underfilled, choose the one that locally looks least supported (most in need of help).
# Step 9 gives a targeted rebalancing mechanism. Releases are not pure “leave and wander”, they can also feed needed agents into good sites that are below their low bands.
# Steps 6 and 7 consider local bands overfill. Step 8 consider  global site overfill. If both, consider the maximum probability. 


# The whole simualtion group
# ---------------- Simulation ----------------
def simulate_one_soft(cfg: Cfg, rng: np.random.Generator) -> Dict[str, Any]:
    state, sites = init_env(cfg, rng)                                          # Initialize agents (state) and sites (sites) from the config.

    # 1. Capacity thresholds and bands
    Qs = int(np.ceil(cfg.Q_start_frac * cfg.cap_each))                         # thresholds for opening/closing sites (used in update_open)
    Qp = int(np.ceil(cfg.Q_stop_frac  * cfg.cap_each))                         # Q_start_frac and Q_stop_frac are fractions of capacity
    C = sites["C"]                                                             # capacity vector per site
    band_low  = np.floor((1.0 - cfg.band_frac) * C).astype(int)                # the target range for committed agents at site j
    band_high = np.ceil((1.0 + cfg.band_frac) * C).astype(int)                 # the target range for committed agents at site j

    # 2. Logs and lock state
    T, S, N = cfg.T, cfg.S, cfg.N                                              #
    c_log = np.zeros((T, S), dtype=float)                                      # fraction of agents committed to site j at time t.
    u_log = np.zeros(T, dtype=float)                                           # fraction uncommitted at time t
    set_log: List[Tuple[int, ...]] = []                                        # top-m sites (by committed count) at time t
    sir_S = np.zeros(T, dtype=int)                                             # total SIR counts
    sir_I = np.zeros(T, dtype=int)
    sir_R = np.zeros(T, dtype=int)

    lock_low_ctr  = np.zeros(S, dtype=int)                                    # counters for how long site j has been above low/high band
    lock_high_ctr = np.zeros(S, dtype=int)                                   
    low_locked  = np.zeros(S, dtype=bool)                                      
    high_locked = np.zeros(S, dtype=bool)                                     # low_locked[j], high_locked[j]: boolean lock arrays (used in commit/release).
    enable_locks = False                                                      # global switch; locks are computed every step, but only used when this becomes True.

    # 3. Quality-based “top m” sites and neighbors
    S_quality = tuple(np.argsort(-sites["q"])[:cfg.m])                        # S_quality: indices of the top m sites by quality q (0-based).
    S_quality_set = set(S_quality)                                            # same as a set; used in biases, reassignment, and in T* detection.   

    neigh_lists = build_neighbor_lists(state["pos"], cfg.R, cfg.arena)        # neigh_lists: neighbors within radius R (spatial graph).
    recent_sets: List[Tuple[int, ...]] = []                                   # a sliding window of top-m sets, used to detect when the decision has stabilized.            

    # 4. Main time loop
    # 4.1 Neighbor lists refresh (every nbr_stride)
    for t in range(T):
        if (t % cfg.nbr_stride) == 0 or t == 0:
            neigh_lists = build_neighbor_lists(state["pos"], cfg.R, cfg.arena)

        # 4.2 SIR infection step
        sir_step(state, neigh_lists, cfg, rng)
        
        #4.3 Local statistics and site “open” status
        hat_f, supp, c_counts, n_rival, deg, _ = local_stats_from_lists(state, neigh_lists, S, cfg)
        # local_stats_from_lists
            # hat_f[i, j]: local dancing support fraction for site j around agent i
            # supp[i, j]: total “support” (dancers + committed) around agent i
            # c_counts[i, j]: local committed neighbors for site j (we used this above)
            # n_rival[i, j]: rivals for inhibition
            # deg[i]: degree of agent i
            
        state["open"] = update_open(state["open"], supp, Qs, Qp)
        # Uses supp and thresholds Qs, Qp to toggle state["open"][i, j]
            # open when support ≥ Qs,
            # close when support ≤ Qp
            # otherwise keep previous status
        
        omega = shortlist(state, sites, supp, state["open"], cfg.m)
        # For each agent i, builds omega[i]: top m candidate sites given
            # quality q
            # local support supp[i, :]
            # and only among sites with open[i, j] == True
            
        # 4.4 Core behavior updates in each step
        
        # 1. Commit (capacity-aware, local, soft): Uses local c_counts[i, j], bands, locks, and S_quality_set to decide if uncommitted agents commit to sites.
        commit_soft_local(state, sites, omega, rng,
                          band_low, band_high, c_counts,
                          low_locked, high_locked, enable_locks,
                          S_quality_set, cfg, alpha_c=1.0)
        
        #  2. Adoption (dancing): For eligible agents, uses mix of prior pi and local hat_f[i] to start new dances (set s, tau).
        adoption(state, sites, hat_f, cfg.lam, rng, cfg)
        
        # 3. Dancers may stop due to rivals (n_rival), unless they are zealots. Applies refractory r when they stop.
        inhibition(state, n_rival, deg, cfg.beta, rng, cfg, S_quality_set)
        
        # Release (capacity-aware, local, soft). Committed agents may release from sites that look overfull locally or are high-locked.
        # Starve attackers can drop from good sites. Released agents may reassign to underfilled good sites.
        release_soft_local(state, sites, rng, band_high, c_counts,
                           low_locked, high_locked, enable_locks,
                           S_quality_set, band_low, cfg)
        
        # 5. Refractory countdown
        state["r"][state["r"] > 0] -= 1
        
        # Motion
        # Dancers toward their sites (step_d). Committed agents toward their sites (step_c).
        # Uncommitted agents via random walk (step_u). Susceptible agents move away from infected neighbors (repulsion).
        # Add global noise, clip to arena.
        motion(state, sites, cfg, rng, neigh_lists)

    # 4.5 Logging committed fractions and SIR
        ctmp = np.zeros(S, dtype=int)                   # global number of committed agents at site j.
        kv, kc = np.unique(state["k"][state["y"] == 1], return_counts=True)
        for jj, cc in zip(kv, kc):
            if jj >= 0: ctmp[jj] = cc
        c_log[t] = ctmp / N                             # c_log[t, j] = ctmp[j]/N: fraction committed to j
        u_log[t] = 1.0 - c_log[t].sum()                 # u_log[t]: fraction uncommitted = 1 minus sum of committed fractions.
        cur_topm = tuple(np.argsort(-ctmp)[:cfg.m])     # cur_topm: indices of top m sites by committed count (global).
        set_log.append(cur_topm)                        # set_log[t]: store that tuple for analysis.

        sir_S[t] = int(state["S"].sum())  
        sir_I[t] = int(state["I"].sum())
        sir_R[t] = int(state["R"].sum())               # Log global SIR counts

# 4.6 Update lock counters and locks
        for j in range(S):
            if ctmp[j] >= (band_low[j] + cfg.lock_margin_low):
                lock_low_ctr[j] += 1
            else:
                lock_low_ctr[j] = 0
            if ctmp[j] >= (band_high[j] - cfg.lock_margin_high):
                lock_high_ctr[j] += 1
            else:
                lock_high_ctr[j] = 0
        low_locked  = lock_low_ctr  >= cfg.lock_grace  # These locks are then used in commit_soft_local and release_soft_local.
        high_locked = lock_high_ctr >= cfg.lock_grace
        
# 4.7 Detect stable decision (T*, “lock-after-Tstar”)
        recent_sets.append(cur_topm)                        # Maintain a sliding window of the most recent H_stable top-m sets (cur_topm)
        if len(recent_sets) > cfg.H_stable:                 # When we have exactly H_stable entries
            recent_sets.pop(0)
        if cfg.lock_after_Tstar and (len(recent_sets) == cfg.H_stable):     
            stable = all(recent_sets[k] == recent_sets[0] for k in range(1, cfg.H_stable))
            if stable and set(recent_sets[0]) == S_quality_set:             # # Also require set(recent_sets[0]) == S_quality_set, i.e., the top-m sites by committed count are exactly the top-m sites by quality
                enable_locks = True                                         # If both hold and cfg.lock_after_Tstar is True

# 5. Return all results
    return dict(
        c=c_log, u=u_log, sites=sites, sets=set_log,
        sir=dict(S=sir_S, I=sir_I, R=sir_R),
        state_last=state,
        derived=dict(Q_start=Qs, Q_stop=Qp, band_low=band_low, band_high=band_high)
    )

# c: time series of committed fractions per site.
# u: time series of uncommitted fraction.
# sites: site data (positions, quality q, capacity C, prior pi, etc.).

# sets: time series of top-m sets by committed count.
# sir: time series of S, I, R counts.
# state_last: final agent state (positions, commitments, SIR).
# derived: thresholds and bands used.


# Compute metrics
# ---------------- Metrics ----------------
def detect_Tstar(sets: List[Tuple[int, ...]], H: int, m: int) -> int:       # 1when do the top-m sites stabilize? T^* is the first time when the top-m set has stayed constant for H steps. (the same as the best?)
    T = len(sets)   
    for t in range(0, T - H + 1):                                           # H is the required stability window length (cfg.H_stable in the sim).
        base = sets[t]
        if len(set(base)) != m: continue
        ok = True
        for k in range(1, H):
            if sets[t + k] != base: ok = False; break
        if ok: return t + H - 1
    return T - 1

# 2. first time all targets hit thresholds
def first_time_all_ge(cN: np.ndarray, target_set: Tuple[int, ...], thresh: np.ndarray) -> int:
    T = cN.shape[0]                                                 # number of agents at site j at time t (integer).
    for t in range(T):
        if all(cN[t, j] >= int(thresh[j]) for j in target_set):     # For all j in target_set, is cN[t, j] ≥ thresh[j]?
            return t                                                # Returns the first time this happens.
    return T - 1
# t_first_low: first time all top-quality sites reach at least their low band.
# t_first_hard: first time they reach full capacity C.


# 3. binomial confidence interval. Classic Wilson score interval for a Bernoulli probability.
def wilson_ci(k_success: int, n: int, z: float = 1.96):           # Inputs: successes k_success, trials n, z-score (1.96 for ~95% CI).
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k_success / n
    denom = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    half = z/denom * sqrt(p*(1-p)/n + z*z/(4*n*n))
    return p, max(0.0, center - half), min(1.0, center + half)    # Returns (p_hat, lower, upper) for the underlying probability.


# 4. mean_ci: mean ± CI for real values
def mean_ci(values: Iterable[float], z: float = 1.96):   # Turns values into a list, computes sample mean and std
    vals = list(values); n = len(vals)                   # # Turns values into a list, computes sample mean and std
    if n == 0: return 0.0, 0.0, 0.0
    m = float(np.mean(vals))
    if n == 1: return m, m, m
    sd = float(np.std(vals, ddof=1))
    half = z * sd / sqrt(n)
    return m, m - half, m + half                        # Returns (mean, lower, upper) where lower/upper is mean ± z * (sd / √n). Used in aggreated runs


# 5. longest_true_window: longest streak of “True”
def longest_true_window(x: np.ndarray) -> tuple[int, int, int]:
    best_len = 0; best_s = -1; cur_s = -1; cur_len = 0                 # x[t] is a boolean sequence (e.g. “all top sites above band_low at time t?”).
    for t, v in enumerate(x):                                          # Finds the longest contiguous run of True values.
        if v:
            if cur_len == 0:
                cur_s = t
            cur_len += 1
            if cur_len > best_len:
                best_len = cur_len
                best_s = cur_s
        else:
            cur_len = 0; cur_s = -1
    if best_len == 0:
        return 0, -1, -1
    return best_len, best_s, best_s + best_len - 1                     # You use this for “how long did we maintain coverage above low / high bands?”. If no, returns (0, -1, -1).



# 6. first_sustained_window: first run of length ≥ L
def first_sustained_window(x: np.ndarray, L: int, start_at: int = 0) -> tuple[bool, int, int]:
    T = len(x)
    if L <= 0 or T == 0 or start_at >= T:
        return False, -1, -1
    run = 0; s = -1
    for t in range(start_at, T):
        if x[t]:
            if run == 0:
                s = t
            run += 1
            if run >= L:
                return True, s, t
        else:
            run = 0; s = -1
    return False, -1, -1


# 7. analyze_run_goal: put everything together
def analyze_run_goal(run: Dict[str, Any], cfg: Cfg) -> Dict[str, Any]:
    c_log, sets = run["c"], run["sets"]
    N, m = cfg.N, cfg.m
    q, C = run["sites"]["q"], run["sites"]["C"]
    band_low = run["derived"]["band_low"]
    band_high = run["derived"]["band_high"]

    S_quality = tuple(np.argsort(-q)[:m])
    Tstar = detect_Tstar(sets, cfg.H_stable, m)
    S_star = tuple(sorted(set(sets[Tstar])))

    acc_m = float(int(set(S_star) == set(S_quality)))
    jacc = len(set(S_star) & set(S_quality)) / len(set(S_star) | set(S_quality))
    q_truth = q[list(S_quality)].sum()
    q_star  = q[list(S_star)].sum()
    regret = float((q_truth - q_star) / max(1e-9, q_truth))
    cN = (c_log * N).astype(int)

    t_first_low   = first_time_all_ge(cN, S_quality, band_low)
    t_first_hard  = first_time_all_ge(cN, S_quality, C)
    filled_by_T = int(t_first_low < (cN.shape[0] - 1))

    sum_at_Tstar = int((cN[Tstar, list(S_quality)]).sum())
    sum_final    = int((cN[-1,    list(S_quality)]).sum())

    all_above_low = np.array([
        all(cN[t, j] >= int(band_low[j]) for j in S_quality)
        for t in range(cN.shape[0])
    ], dtype=bool)
    all_above_high = np.array([
        all(cN[t, j] >= int(band_high[j]) for j in S_quality)
        for t in range(cN.shape[0])
    ], dtype=bool)

    low_len_any, low_s_any, low_e_any = longest_true_window(all_above_low)
    high_len_any, high_s_any, high_e_any = longest_true_window(all_above_high)

    post_mask_low = all_above_low.copy(); post_mask_low[:max(0, Tstar)] = False
    post_mask_high = all_above_high.copy(); post_mask_high[:max(0, Tstar)] = False
    low_len_post, low_s_post, low_e_post = longest_true_window(post_mask_low)
    high_len_post, high_s_post, high_e_post = longest_true_window(post_mask_high)

    cov_low_all = float(all_above_low.mean())
    cov_low_post = float(post_mask_low.mean()) if post_mask_low.size > 0 else 0.0
    cov_high_all = float(all_above_high.mean())
    cov_high_post = float(post_mask_high.mean()) if post_mask_high.size > 0 else 0.0

    Lreq = int(cfg.sustain_L)
    low_found_any, lowL_s_any, lowL_e_any = first_sustained_window(all_above_low, Lreq, start_at=0)
    low_found_post, lowL_s_post, lowL_e_post = first_sustained_window(all_above_low, Lreq, start_at=max(0, Tstar))
    high_found_any, highL_s_any, highL_e_any = first_sustained_window(all_above_high, Lreq, start_at=0)
    high_found_post, highL_s_post, highL_e_post = first_sustained_window(all_above_high, Lreq, start_at=max(0, Tstar))

    bad_set = tuple(sorted(set(range(len(q))) - set(S_quality)))
    bad_share = c_log[:, list(bad_set)].sum(axis=1)
    bad_auc = float(bad_share.mean())
    bad_peak = float(bad_share.max())
    bad_peak_time = int(np.argmax(bad_share))
    bad_after_T = float(bad_share[max(0, Tstar):].mean()) if Tstar < c_log.shape[0]-1 else float(bad_share[-1])
    bad_final = float(bad_share[-1])

    # Infection metrics
    sir_S = np.asarray(run["sir"]["S"], dtype=float)
    sir_I = np.asarray(run["sir"]["I"], dtype=float)

    peak_I = float(np.max(sir_I)) if sir_I.size > 0 else 0.0
    peak_I_frac = peak_I / max(1, N)

    final_I = float(sir_I[-1]) if sir_I.size > 0 else 0.0
    final_I_frac = final_I / max(1, N)

    ever_infected_final = float(N - sir_S[-1]) if sir_S.size > 0 else 0.0
    ever_infected_frac_final = ever_infected_final / max(1, N)

    # Paper metric: fraction of agents ever infected by the final time.
    F_inf = ever_infected_frac_final

    counts = (c_log * N).astype(int)
    tv = np.abs(np.diff(counts, axis=0)).sum(axis=1).sum() / 2
    switches_per_agent_total = float(tv / max(1, N))
    counts_post = counts[max(0, Tstar):]
    if counts_post.shape[0] > 1:
        tv_post = np.abs(np.diff(counts_post, axis=0)).sum(axis=1).sum() / 2
        switches_per_agent_post = float(tv_post / max(1, N))
    else:
        switches_per_agent_post = 0.0

    return dict(
        Tstar=Tstar, acc_m=acc_m, jaccard=jacc, regret=regret,
        t_first_low=t_first_low, t_first_hard=t_first_hard,
        filled_by_T=filled_by_T, sum_at_Tstar=sum_at_Tstar, sum_final=sum_final,
        all_low_len_any=low_len_any, all_low_start_any=low_s_any, all_low_end_any=low_e_any,
        all_high_len_any=high_len_any, all_high_start_any=high_s_any, all_high_end_any=high_e_any,
        all_low_len_postT=low_len_post, all_low_start_postT=low_s_post, all_low_end_postT=low_e_post,
        all_high_len_postT=high_len_post, all_high_start_postT=high_s_post, all_high_end_postT=high_e_post,
        all_low_cov_frac=cov_low_all, all_low_cov_frac_postT=cov_low_post,
        all_high_cov_frac=cov_high_all, all_high_cov_frac_postT=cov_high_post,
        sustain_L=Lreq,
        lowL_found_any=int(low_found_any), lowL_first_start_any=lowL_s_any if low_found_any else -1, lowL_first_end_any=lowL_e_any if low_found_any else -1,
        lowL_found_postT=int(low_found_post), lowL_first_start_postT=lowL_s_post if low_found_post else -1, lowL_first_end_postT=lowL_e_post if low_found_post else -1,
        highL_found_any=int(high_found_any), highL_first_start_any=highL_s_any if high_found_any else -1, highL_first_end_any=highL_e_any if high_found_any else -1,
        highL_found_postT=int(high_found_post), highL_first_start_postT=highL_s_post if high_found_post else -1, highL_first_end_postT=highL_e_post if high_found_post else -1,
        bad_auc=bad_auc, bad_peak=bad_peak, bad_peak_time=bad_peak_time,
        bad_after_T=bad_after_T, bad_final=bad_final,
        peak_I=peak_I, peak_I_frac=peak_I_frac,
        final_I=final_I, final_I_frac=final_I_frac,
        ever_infected_final=ever_infected_final,
        ever_infected_frac_final=ever_infected_frac_final,
        F_inf=F_inf,
        switches_per_agent_total=switches_per_agent_total,
        switches_per_agent_postT=switches_per_agent_post
    )

# Se our documents for metrics analysis, and what are important and how to connect metrics to our dynamics


# ---------------- Runner & plotting ----------------
# 1. Small helpers: Make sure a directory exists (for saving figures/animations) and return its absolute path.
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)
    return os.path.abspath(p)

# 2 Save a matplotlib figure, close it to free memory, and print where it was saved
def savefig_and_echo(fig, path: str):
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f"[saved] {os.path.abspath(path)}")

# 3. Given an array of shape (runs, T, S) (or similar), compute: and mean ± z * standard error (≈ 95% CI if z=1.96).
def mean_and_ci_over_runs(arr: np.ndarray, axis: int = 0, z: float = 1.96):
    mean = arr.mean(axis=axis)
    std = arr.std(axis=axis, ddof=1)
    n = arr.shape[axis]
    se = std / np.sqrt(max(1, n))
    lo = mean - z * se
    hi = mean + z * se
    return mean, lo, hi

# 4. Plotting: committed agents and undecided fraction
def plot_overlays_with_ci(Cstack: np.ndarray, Ustack: np.ndarray, cfg: Cfg, outdir: str):
    if not cfg.plots:
        return
    runs, T, S = Cstack.shape[0], Cstack.shape[1], Cstack.shape[2]
    Ccounts = Cstack * cfg.N
    Ucounts = Ustack * cfg.N
    Cmean, Clo, Chi = mean_and_ci_over_runs(Ccounts, axis=0)
    Umean, Ulo, Uhi = mean_and_ci_over_runs(Ucounts, axis=0)
    cmap = get_cmap("viridis")

    top_m_idx = np.argsort(-np.array(cfg.q_desc[:cfg.S], dtype=float))[:cfg.m]
    top_m = set(top_m_idx.tolist())
    bad_set = set(int(b) for b in cfg.bad_sites)

    fig, ax = plt.subplots(figsize=(11, 6))

    # faint individual-run traces
    for r in range(runs):
        Cr = Ccounts[r]
        for j in range(S):
            ax.plot(Cr[:, j], color=cmap(j / max(1, S-1)), alpha=0.05, lw=0.7)

    # per-site mean ± CI with style by category
    for j in range(S):
        col = cmap(j / max(1, S-1))
        is_top = (j in top_m)
        is_bad = (j in bad_set)
        # style
        lw = 2.8 if (is_top or is_bad) else 1.6
        zorder = 6 if (is_top or is_bad) else 4
        ls = '-' if is_top else (':' if is_bad else '-')
        pefx = [pe.Stroke(linewidth=lw+1.2, foreground="white", alpha=0.5), pe.Normal()] if cfg.pretty else []
        ax.plot(Cmean[:, j], color=col, alpha=1.0, lw=lw, ls=ls, zorder=zorder, path_effects=pefx)
        ax.fill_between(np.arange(T), Clo[:, j], Chi[:, j], color=col,
                        alpha=0.10 if (is_top or is_bad) else 0.06, linewidth=0)

    # cosmetics and legend
    if cfg.pretty:
        ax.set_title(f"Committed counts (runs={runs}) — mean ± 95% CI", pad=12)
        ax.grid(True, which="major", axis="both", linestyle=":", alpha=0.35)
        top_handle = Line2D([0],[0], color="black", lw=3.0, ls='-',
                            label=f"Top-{cfg.m} sites (mean)",
                            path_effects=[pe.Stroke(linewidth=4.2, foreground="white", alpha=0.6), pe.Normal()])
        bad_handle = Line2D([0],[0], color="black", lw=3.0, ls=':',
                            label="Bad sites (mean - per site)",
                            path_effects=[pe.Stroke(linewidth=4.2, foreground="white", alpha=0.6), pe.Normal()])
        ax.legend(handles=[top_handle, bad_handle], loc="upper left", frameon=False)
    else:
        ax.set_title(f"Committed counts (runs={runs}) mean ± 95% CI")
        ax.legend([f"Top-{cfg.m} (dashed)", "Bad (dotted)"], loc="upper left", frameon=False)

    ax.set_xlabel("tick"); ax.set_ylabel("agents committed")
    savefig_and_echo(fig, os.path.join(outdir, "committed_overlay.png"))

    # undecided panel
    fig, ax = plt.subplots(figsize=(11, 4))
    for r in range(runs):
        ax.plot(Ucounts[r], color="gray", alpha=0.1 if cfg.pretty else 0.25, lw=0.9)
    ax.plot(Umean, color="black", lw=2.4 if cfg.pretty else 1.8, label="mean",
            path_effects=[pe.Stroke(linewidth=3.8, foreground="white", alpha=0.6), pe.Normal()] if cfg.pretty else [])
    ax.fill_between(np.arange(T), Ulo, Uhi, color="gray", alpha=0.20, linewidth=0, label="95% CI")
    ax.set_title(f"Undecided (runs={runs}) — mean ± 95% CI" if cfg.pretty else f"Undecided (runs={runs})")
    ax.set_xlabel("tick"); ax.set_ylabel("undecided agents")
    if cfg.pretty: ax.grid(True, linestyle=":", alpha=0.35)
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    savefig_and_echo(fig, os.path.join(outdir, "undecided_overlay.png"))



# Plotting SIR curves. Epidemic macro-dynamics across the swarm experiments.
def plot_sir_curves(sir_list: List[Dict[str, np.ndarray]], cfg: Cfg, outdir: str):
    if not cfg.plots or not cfg.sir_on:
        return
    T = len(sir_list[0]["I"])
    Smat = np.stack([x["S"] for x in sir_list], axis=0)
    Imat = np.stack([x["I"] for x in sir_list], axis=0)
    Rmat = np.stack([x["R"] for x in sir_list], axis=0)

    def mean_ci_axis(mat):
        mean = mat.mean(axis=0)
        std = mat.std(axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros_like(mean)
        n = mat.shape[0]
        se = std / np.sqrt(max(1, n))
        lo = mean - 1.96 * se
        hi = mean + 1.96 * se
        return mean, lo, hi

    Smean, Slo, Shi = mean_ci_axis(Smat)
    Imean, Ilo, Ihi = mean_ci_axis(Imat)
    Rmean, Rlo, Rhi = mean_ci_axis(Rmat)

    t = np.arange(T)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(t, Smean, lw=2.0, label="S")
    ax.fill_between(t, Slo, Shi, alpha=0.12, linewidth=0)
    ax.plot(t, Imean, lw=2.0, label="I")
    ax.fill_between(t, Ilo, Ihi, alpha=0.12, linewidth=0)
    ax.plot(t, Rmean, lw=2.0, label="R")
    ax.fill_between(t, Rlo, Rhi, alpha=0.12, linewidth=0)
    ax.set_title("SIR aggregates mean and 95% CI")
    ax.set_xlabel("tick"); ax.set_ylabel("agents")
    if cfg.pretty: ax.grid(True, linestyle=":", alpha=0.35)
    ax.legend(loc="best", frameon=False)
    savefig_and_echo(fig, os.path.join(outdir, "sir_curves.png"))

# ---------------- Animation ----------------
def make_animation(cfg: Cfg, run_out: Dict[str, Any], anim_path: str):
    cmap_sites = get_cmap("viridis")
    bad_sites_set = set(int(b) for b in cfg.bad_sites)
    top_m_set = set(sorted(np.argsort(-np.array(cfg.q_desc[:cfg.S]))[:cfg.m]))

    def face_color(j: int):
        # viridis for all sites
        denom = max(1, cfg.S - 1)
        return cmap_sites(j / denom)

    rng = np.random.default_rng(cfg.seed0 + 99999)
    state, sites = init_env(cfg, rng)
    T = cfg.T
    pos_hist, I_hist, y_hist, k_hist, neigh_hist = [], [], [], [], []

    neigh_lists = build_neighbor_lists(state["pos"], cfg.R, cfg.arena)
    for t in range(T):
        if (t % cfg.nbr_stride) == 0 or t == 0:
            neigh_lists = build_neighbor_lists(state["pos"], cfg.R, cfg.arena)

        sir_step(state, neigh_lists, cfg, rng)

        hat_f, supp, c_counts, n_rival, deg, _ = local_stats_from_lists(state, neigh_lists, cfg.S, cfg)
        state["open"] = update_open(state["open"], supp,
                                    int(np.ceil(cfg.Q_start_frac * cfg.cap_each)),
                                    int(np.ceil(cfg.Q_stop_frac  * cfg.cap_each)))
        omega = shortlist(state, sites, supp, state["open"], cfg.m)
        S_quality = tuple(np.argsort(-sites["q"])[:cfg.m])
        S_quality_set = set(S_quality)

        S = cfg.S
        low_locked = np.zeros(S, dtype=bool); high_locked = np.zeros(S, dtype=bool)
        band_low  = np.floor((1.0 - cfg.band_frac) * sites["C"]).astype(int)
        band_high = np.ceil((1.0 + cfg.band_frac) * sites["C"]).astype(int)

        commit_soft_local(state, sites, omega, rng, band_low, band_high, c_counts,
                          low_locked, high_locked, False, S_quality_set, cfg, alpha_c=1.0)
        adoption(state, sites, hat_f, cfg.lam, rng, cfg)
        inhibition(state, n_rival, deg, cfg.beta, rng, cfg, S_quality_set)
        release_soft_local(state, sites, rng, band_high, c_counts,
                           low_locked, high_locked, False, S_quality_set, band_low, cfg)
        state["r"][state["r"] > 0] -= 1
        motion(state, sites, cfg, rng, neigh_lists)

        pos_hist.append(state["pos"].copy())
        I_hist.append(state["I"].copy())
        y_hist.append(state["y"].copy())
        k_hist.append(state["k"].copy())
        neigh_hist.append([arr.copy() for arr in neigh_lists])

    fig, ax = plt.subplots(figsize=(8.8, 6.6))
    ax.set_xlim(0, cfg.arena[0]); ax.set_ylim(0, cfg.arena[1])
    ax.set_aspect('equal', 'box')
    ax.set_title("Swarm ABM", pad=10)
    if cfg.pretty:
        ax.grid(True, linestyle=":", alpha=0.25)

    # Sites (static): viridis face for all; edges by category (bad red, else top gold, else black)
    site_faces = [face_color(j) for j in range(cfg.S)]
    site_edges = []
    site_lws   = []
    for j in range(cfg.S):
        if j in bad_sites_set:
            site_edges.append(BAD_EDGE_RED)
            site_lws.append(2.6)
        elif j in top_m_set:
            site_edges.append(TOP_GOLD_EDGE)
            site_lws.append(2.2)
        else:
            site_edges.append('k')
            site_lws.append(0.9)

    ax.scatter(sites["pos"][:,0], sites["pos"][:,1],
               s=140, marker='s', color=site_faces,
               edgecolor=site_edges, linewidths=site_lws, zorder=3)

    for j in range(cfg.S):
        ax.text(sites["pos"][j,0], sites["pos"][j,1], f"{j}",
                fontsize=10, fontweight="bold", ha="center", va="center",
                color="white", zorder=4,
                path_effects=[pe.Stroke(linewidth=1.8, foreground="black"), pe.Normal()])

    # Agents
    scat   = ax.scatter([], [], s=20, marker='o', linewidths=0.7, edgecolors='k', zorder=2.5)
    scat_x = ax.scatter([], [], s=72 if cfg.pretty else 60, marker='X',
                        linewidths=2.2 if cfg.pretty else 1.2,
                        facecolors=SCARLET, edgecolors=SCARLET_EDGE, zorder=2.7)
    time_text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", ha="left",
                        fontsize=10, fontweight="bold",
                        path_effects=[pe.Stroke(linewidth=2.0, foreground="white", alpha=0.7), pe.Normal()])

    # Edges
    lc = LineCollection([], colors=EDGES_GRAY, linewidths=0.8, alpha=0.55, zorder=1)
    ax.add_collection(lc)

    # Legend (only ○ and X; plus outlines for sites)
    legend_handles = [
        Line2D([0],[0], marker='o', color='none', markerfacecolor=UNDECIDED_GRAY,
               markeredgecolor='k', markersize=7, label="Agent (○)"),
        Line2D([0],[0], marker='X', color='none', markerfacecolor=SCARLET,
               markeredgecolor=SCARLET_EDGE, markersize=8, label="Infected (X)"),
        Patch(facecolor='white', edgecolor=TOP_GOLD_EDGE, linewidth=2.2, label=f"Top-{cfg.m} site (outline)"),
        Patch(facecolor='white', edgecolor=BAD_EDGE_RED, linewidth=2.6, label="Bad site (red edge)")
    ]
    leg = ax.legend(handles=legend_handles, loc="lower right", frameon=True, framealpha=0.9)
    leg.get_frame().set_edgecolor("0.2")

    def agent_site_colors(pos, y_vec, k_vec):
        N = pos.shape[0]
        colors = np.full(N, UNDECIDED_GRAY, dtype=object)
        committed_idx = np.flatnonzero(y_vec == 1)
        if committed_idx.size > 0:
            for idx in committed_idx:
                j = int(k_vec[idx])
                if j >= 0:
                    colors[idx] = face_color(j)
        return colors

    def build_edge_segments(positions, neigh_lists_frame):
        segs = []
        for i, nbrs in enumerate(neigh_lists_frame):
            pi = positions[i]
            for j in nbrs:
                if j > i:
                    pj = positions[j]
                    segs.append([pi, pj])
        return segs

    def update(frame_idx):
        pos = pos_hist[frame_idx]
        I = I_hist[frame_idx]
        y = y_hist[frame_idx]
        k = k_hist[frame_idx]
        neighs = neigh_hist[frame_idx]

        idx_I = np.flatnonzero(I) if cfg.sir_on else np.array([], dtype=int)
        idx_all = np.arange(pos.shape[0])
        idx_nonI = np.setdiff1d(idx_all, idx_I, assume_unique=True)

        cols_all = np.asarray(agent_site_colors(pos, y, k), dtype=object)

        if idx_nonI.size > 0:
            scat.set_offsets(pos[idx_nonI])
            scat.set_color(cols_all[idx_nonI])
        else:
            scat.set_offsets(np.empty((0, 2)))

        if idx_I.size > 0:
            scat_x.set_offsets(pos[idx_I])
        else:
            scat_x.set_offsets(np.empty((0, 2)))

        segs = build_edge_segments(pos, neighs)
        lc.set_segments(segs)

        time_text.set_text(f"tick={frame_idx}")
        return scat, scat_x, lc, time_text

    frames = len(pos_hist)
    anim = FuncAnimation(fig, update, frames=frames, interval=cfg.anim_interval, blit=False)

    if cfg.anim_writer.lower() == "ffmpeg":
        writer = FFMpegWriter(fps=cfg.anim_fps, metadata=dict(artist="ABM"), bitrate=1800)
        anim.save(anim_path, writer=writer, dpi=cfg.anim_dpi)
    else:
        writer = PillowWriter(fps=cfg.anim_fps)
        anim.save(anim_path.replace(".mp4", ".gif"), writer=writer, dpi=cfg.anim_dpi)

    plt.close(fig)
    print(f"[saved] {os.path.abspath(anim_path)}")

# -------------------
# Running many simulations and stacking results
def run_suite(cfg: Cfg):                                            # Loops over cfg.runs Monte Carlo runs.
    runs, metrics, all_c, all_u, all_sir = [], [], [], [], []
    for r in range(cfg.runs):                                       # For each run  
        rng = np.random.default_rng(cfg.seed0 + 1000 + r)           # Create a new random number generator with a unique seed for this run
        out = simulate_one_soft(cfg, rng)                           # calls simulate_one_soft
        runs.append(out)
        metrics.append(analyze_run_goal(out, cfg))                  # computes metrics with analyze_run_goal
        all_c.append(out["c"])                                      # collects c (committed fractions)
        all_u.append(out["u"])                                      # collects u (undecided fractions)
        all_sir.append(out["sir"])                                  # collects sir (SIR model data)
    df = pd.DataFrame(metrics)                                      # pandas DataFrame of metrics (one row per run)
    Cstack = np.stack(all_c, axis=0)                                # stack committed fractions arrays. array of shape (runs, T, S)                
    Ustack = np.stack(all_u, axis=0)                                # stack undecided fractions arrays. (runs, T)
    return runs, df, Cstack, Ustack, all_sir                        # list of SIR dicts


# Printing ensemble metrics nicely
def print_goal_ensemble(df: pd.DataFrame):
    n = len(df)
    def w(label, col):
        k = int(round(float(df[col].sum())))
        p, lo, hi = wilson_ci(k, n)
        print(f"{label:40s}: {p:.3f}  (Wilson 95% CI [{lo:.3f}, {hi:.3f}])")
    def mci(label, col, fmt="{:.1f}"):
        m, lo, hi = mean_ci(df[col].to_numpy())
        print(f"{label:40s}: {fmt.format(m)} (95% CI [{fmt.format(lo)}, {fmt.format(hi)}])")

    print("\n=== Goal-Focused Metrics (quality-top-m) ===")
    w("Acc@T*  (S*==S_quality)", "acc_m")
    mci("Jaccard@T*", "jaccard", fmt="{:.3f}")
    mci("Regret@T*",  "regret",  fmt="{:.3f}")
    w("Filled-by-T (band-low)", "filled_by_T")
    mci("T* (stability time)", "Tstar")
    mci("FirstAllLow (ticks)", "t_first_low")
    mci("FirstAllCap (ticks)", "t_first_hard")
    m, lo, hi = mean_ci(df["sum_at_Tstar"].to_numpy()); print(f"{'Sum@T* over S_quality':40s}: {m:.1f} (95% CI [{lo:.1f}, {hi:.1f}])")
    m, lo, hi = mean_ci(df["sum_final"].to_numpy());    print(f"{'Sum@Final over S_quality':40s}: {m:.1f} (95% CI [{lo:.1f}, {hi:.1f}])")

    df_low_succ = df[df["filled_by_T"] == 1] if "filled_by_T" in df.columns else pd.DataFrame()
    if len(df_low_succ) > 0:
        m, lo, hi = mean_ci(df_low_succ["t_first_low"].to_numpy())
        print(f"{'FirstAllLow (succ only)':40s}: {m:.1f} (95% CI [{lo:.1f}, {hi:.1f}])")
    if "t_first_hard" in df.columns and len(df) > 0:
        sentinel = int(df["t_first_hard"].max())
        df_cap_succ = df[df["t_first_hard"] < sentinel]
        if len(df_cap_succ) > 0:
            m, lo, hi = mean_ci(df_cap_succ["t_first_hard"].to_numpy())
            print(f"{'FirstAllCap (succ only)':40s}: {m:.1f} (95% CI [{lo:.1f}, {hi:.1f}])")

    print("\n=== Sustained Coverage Metrics (ALL true top-m simultaneously) ===")
    mci("AllLow window len (any)", "all_low_len_any")
    mci("AllLow start (any)", "all_low_start_any")
    mci("AllLow end (any)", "all_low_end_any")
    mci("AllHigh window len (any)", "all_high_len_any")
    mci("AllHigh start (any)", "all_high_start_any")
    mci("AllHigh end (any)", "all_high_end_any")
    mci("AllLow window len (post T*)", "all_low_len_postT")
    mci("AllLow start (post T*)", "all_low_start_postT")
    mci("AllLow end (post T*)", "all_low_end_postT")
    mci("AllHigh window len (post T*)", "all_high_len_postT")
    mci("AllHigh start (post T*)", "all_high_start_postT")
    mci("AllHigh end (post T*)", "all_high_end_postT")
    mci("AllLow coverage frac", "all_low_cov_frac", fmt="{:.3f}")
    mci("AllLow coverage frac (post T*)", "all_low_cov_frac_postT", fmt="{:.3f}")
    mci("AllHigh coverage frac", "all_high_cov_frac", fmt="{:.3f}")
    mci("AllHigh coverage frac (post T*)", "all_high_cov_frac_postT", fmt="{:.3f}")

    if "sustain_L" in df.columns:
        Lreq = int(round(float(df["sustain_L"].iloc[0])))
        print(f"\nRequired sustained window length L = {Lreq}")
    w("Has AllLow sustained window (any)", "lowL_found_any")
    w("Has AllLow sustained window (post T*)", "lowL_found_postT")
    w("Has AllHigh sustained window (any)", "highL_found_any")
    w("Has AllHigh sustained window (post T*)", "highL_found_postT")

    df_low_any = df[df["lowL_found_any"] == 1]
    if len(df_low_any) > 0:
        mci("First start tick AllLow >=L (any, succ only)", "lowL_first_start_any")
    df_low_post = df[df["lowL_found_postT"] == 1]
    if len(df_low_post) > 0:
        mci("First start tick AllLow >=L (post T*, succ only)", "lowL_first_start_postT")

    df_high_any = df[df["highL_found_any"] == 1]
    if len(df_high_any) > 0:
        mci("First start tick AllHigh >=L (any, succ only)", "highL_first_start_any")
    df_high_post = df[df["highL_found_postT"] == 1]
    if len(df_high_post) > 0:
        mci("First start tick AllHigh >=L (post T*, succ only)", "highL_first_start_postT")

    print("\n=== Attack-Impact Metrics ===")
    mci("Bad AUC (time-avg bad share)", "bad_auc", fmt="{:.3f}")
    mci("Bad peak share", "bad_peak", fmt="{:.3f}")
    mci("Bad peak time (tick)", "bad_peak_time", fmt="{:.1f}")
    mci("Bad share after T*", "bad_after_T", fmt="{:.3f}")
    mci("Bad share @final", "bad_final", fmt="{:.3f}")

    print("\n=== Infection Metrics ===")
    mci("Peak infected fraction", "peak_I_frac", fmt="{:.3f}")
    mci("Final infected fraction", "final_I_frac", fmt="{:.3f}")
    mci("Ever-infected fraction F_inf", "F_inf", fmt="{:.3f}")

    mci("Switches/agent (total)", "switches_per_agent_total", fmt="{:.3f}")
    mci("Switches/agent (post T*)", "switches_per_agent_postT", fmt="{:.3f}")

# ---------------- CLI helpers ----------------
# command-line parsing helpers to pass options like --q-desc or --attacks as strings and turn them into nice Python objects.

# 1. Parse a comma-separated string of quality values into a tuple of floats of length S.
def parse_q_desc(s: str | None, S: int) -> Tuple[float, ...] | None:
    if not s:
        return None
    parts = [float(x.strip()) for x in s.split(",") if x.strip() != ""]
    if len(parts) != S:
        raise ValueError(f"--q-desc must list exactly S={S} values")
    return tuple(parts)

# 2. Parse a comma-separated list of integers (e.g. for bad site indices) into a tuple of ints.
def parse_list_of_ints(s: str | None) -> Tuple[int, ...]:
    if not s or s.lower().strip() == "none":
        return tuple()
    vals = []
    for part in s.split(","):
        part = part.strip()
        if part == "": continue
        vals.append(int(part))
    return tuple(vals)

# Parse a CLI string specifying attack modes into a clean tuple of strings.
def parse_attacks(s: str | None) -> Tuple[str, ...]:
    if not s: return tuple()
    s2 = s.strip().lower()
    if s2 in ("", "none", "off", "0"): return tuple()
    options = []
    for tok in s2.split(","):
        tok = tok.strip()
        if tok in ("zealot", "cluster", "starve"):
            options.append(tok)
    return tuple(sorted(set(options)))


# ---------------- wI parallel sweep helpers ----------------
def parse_list_of_floats(s: str | None) -> Tuple[float, ...]:
    """Parse a comma-separated list of floats, e.g. '1,0.2,0.1,0.01,0.001'."""
    if not s:
        return tuple()
    vals = []
    for part in s.split(","):
        part = part.strip()
        if part:
            vals.append(float(part))
    return tuple(vals)


def _safe_wi_label(wI: float) -> str:
    """Filesystem-safe label, e.g. 0.001 -> 0p001."""
    return (f"{wI:g}").replace("-", "m").replace(".", "p")


def _continuous_summary(df: pd.DataFrame, col: str) -> Dict[str, float]:
    vals = df[col].to_numpy(dtype=float)
    m, lo, hi = mean_ci(vals)
    return {f"{col}_mean": m, f"{col}_lo": lo, f"{col}_hi": hi}


def _binary_summary(df: pd.DataFrame, col: str) -> Dict[str, float]:
    k = int(round(float(df[col].sum())))
    p, lo, hi = wilson_ci(k, len(df))
    return {f"{col}_mean": p, f"{col}_lo": lo, f"{col}_hi": hi}


def summarize_key_metrics(df: pd.DataFrame, wI: float) -> Dict[str, float]:
    """
    Compact metrics for comparing information discounting strengths.
    The sweep is intended to isolate wI, so all other attack/defense
    parameters should be held fixed.
    """
    row: Dict[str, float] = {"wI": float(wI), "n_runs": int(len(df))}

    # Collective decision metrics
    row.update(_binary_summary(df, "acc_m"))
    row.update(_continuous_summary(df, "jaccard"))
    row.update(_continuous_summary(df, "regret"))
    row.update(_continuous_summary(df, "Tstar"))

    # Allocation metrics
    row.update(_binary_summary(df, "filled_by_T"))
    row.update(_continuous_summary(df, "sum_final"))
    row.update(_continuous_summary(df, "all_low_cov_frac_postT"))

    # Time to first successful filling, computed only over successful runs.
    succ = df[df["filled_by_T"] == 1]
    if len(succ) > 0:
        m, lo, hi = mean_ci(succ["t_first_low"].to_numpy(dtype=float))
        row["t_first_low_success_mean"] = m
        row["t_first_low_success_lo"] = lo
        row["t_first_low_success_hi"] = hi
        row["t_first_low_success_n"] = int(len(succ))
    else:
        row["t_first_low_success_mean"] = np.nan
        row["t_first_low_success_lo"] = np.nan
        row["t_first_low_success_hi"] = np.nan
        row["t_first_low_success_n"] = 0

    # Malicious/undesired-site impact metrics already defined in the code.
    row.update(_continuous_summary(df, "bad_auc"))
    row.update(_continuous_summary(df, "bad_peak"))
    row.update(_continuous_summary(df, "bad_final"))

    # Infection metrics
    row.update(_continuous_summary(df, "peak_I"))
    row.update(_continuous_summary(df, "peak_I_frac"))
    row.update(_continuous_summary(df, "final_I"))
    row.update(_continuous_summary(df, "final_I_frac"))
    row.update(_continuous_summary(df, "ever_infected_final"))
    row.update(_continuous_summary(df, "ever_infected_frac_final"))
    row.update(_continuous_summary(df, "F_inf"))

    return row


def run_one_wi_case(base_cfg: Cfg, wI: float, root_outdir: str) -> Dict[str, float]:
    """Run one information-discounting value in its own process/output folder."""
    # Each wI case uses the same base seeds, making comparisons paired by seed.
    cfg = replace(base_cfg)
    cfg.mit_info_wI = float(wI)
    cfg.outdir = os.path.join(root_outdir, f"wI_{_safe_wi_label(wI)}")

    # Safer non-interactive backend when workers run in parallel.
    try:
        plt.switch_backend("Agg")
    except Exception:
        pass

    print(f"[wI={wI:g}] starting {cfg.runs} runs -> {cfg.outdir}")
    runs, df, Cstack, Ustack, sir_list = run_suite(cfg)

    outdir_abs = ensure_dir(cfg.outdir)

    # Save parameters for this case.
    param_path = os.path.join(outdir_abs, "simulation_parameters.txt")
    with open(param_path, "w", encoding="utf-8") as f:
        f.write("=== Core Simulation Parameters ===\n")
        f.write(f"N={cfg.N}, S={cfg.S}, m={cfg.m}, T={cfg.T}, runs={cfg.runs}\n")
        f.write(f"SIR: on={cfg.sir_on}, beta={cfg.sir_beta}, gamma={cfg.sir_gamma}, init_I={cfg.sir_init_I}\n")
        f.write(f"Attacks: {cfg.attacks}\n")
        f.write(f"Bad sites: {cfg.bad_sites}\n")
        f.write(f"Zealot tau multiplier: {cfg.zealot_tau_mult}\n")
        f.write(
            f"Defense: wI={cfg.mit_info_wI}, avoid={cfg.mit_avoid_inf}, "
            f"mask={cfg.mit_mask_mu}, repel={cfg.mit_eta_repel}\n"
        )

    # Save per-run metrics.
    csv_path = os.path.join(outdir_abs, "goal_metrics_per_run.csv")
    df.to_csv(csv_path, index=False)

    # Optional plots, each case to its own directory.
    if cfg.plots:
        plot_overlays_with_ci(Cstack, Ustack, cfg, outdir_abs)
        plot_sir_curves(sir_list, cfg, outdir_abs)

    # Optional animation: one per wI case. Usually leave --animate 0 for sweeps.
    if cfg.animate:
        anim_path = os.path.join(outdir_abs, "abm_first_run.mp4")
        make_animation(cfg, runs[0], anim_path)

    summary = summarize_key_metrics(df, wI)
    print(
        f"[wI={wI:g}] done | "
        f"Acc={summary['acc_m_mean']:.3f}, "
        f"Jaccard={summary['jaccard_mean']:.3f}, "
        f"Filled={summary['filled_by_T_mean']:.3f}, "
        f"BadAUC={summary['bad_auc_mean']:.3f}, "
        f"BadFinal={summary['bad_final_mean']:.3f}, "
        f"F_inf={summary['F_inf_mean']:.3f}"
    )
    return summary


def print_wi_sweep_summary(summary_df: pd.DataFrame) -> None:
    """Print only the key collective-behavior comparison to the terminal."""
    cols = [
        "wI",
        "acc_m_mean",
        "jaccard_mean",
        "filled_by_T_mean",
        "Tstar_mean",
        "t_first_low_success_mean",
        "sum_final_mean",
        "all_low_cov_frac_postT_mean",
        "bad_auc_mean",
        "bad_peak_mean",
        "bad_final_mean",
        "peak_I_frac_mean",
        "final_I_frac_mean",
        "F_inf_mean",
    ]
    shown = summary_df[[c for c in cols if c in summary_df.columns]].copy()
    print("\n=== Information Discounting Sweep: Key Metrics ===")
    print(shown.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("=================================================\n")

# ---------------- main ----------------
# 1. Command-line arguments. “When someone runs python script.py --N 1000 --S 20 --runs 50 ..., capture those options into args.”
# So args.N, args.S, etc. hold the values from the CLI or defaults.
# Sweep parameters without editing the code.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=800)
    ap.add_argument("--S", type=int, default=30)
    ap.add_argument("--m", type=int, default=10)
    ap.add_argument("--ticks", type=int, default=2000)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--R", type=float, default=None)
    ap.add_argument("--arena-w", type=float, default=10.0)
    ap.add_argument("--arena-h", type=float, default=10.0)
    ap.add_argument("--cap", type=int, default=50)
    ap.add_argument("--band-frac", type=float, default=None)
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--Q-start-frac", type=float, default=None)
    ap.add_argument("--Q-stop-frac", type=float, default=None)
    ap.add_argument("--nbr-stride", type=int, default=6)
    ap.add_argument("--gamma-release", type=float, default=None)
    ap.add_argument("--refr", type=int, default=None)
    ap.add_argument("--q-desc", type=str, default=None, help="comma list of S qualities")
    ap.add_argument("--outdir", type=str, default=".data/figs")
    ap.add_argument("--no-plots", action="store_true")

    # controller
    ap.add_argument("--lock-after-tstar", type=int, default=1)
    ap.add_argument("--lock-margin-low", type=int, default=1)
    ap.add_argument("--lock-margin-high", type=int, default=1)
    ap.add_argument("--lock-grace", type=int, default=3)
    ap.add_argument("--core-size", type=int, default=3)
    ap.add_argument("--force-release-high", type=float, default=0.35)
    ap.add_argument("--kappa-admit", type=float, default=0.9)
    ap.add_argument("--kappa-release", type=float, default=0.6)
    ap.add_argument("--bias-reassign-to-under", type=float, default=2.0)

    # SIR
    ap.add_argument("--sir-on", type=int, default=1)
    ap.add_argument("--sir-beta", type=float, default=0.00028)
    ap.add_argument("--sir-gamma", type=float, default=0.0020)
    ap.add_argument("--sir-init-I", type=int, default=3)

    # attacks
    ap.add_argument("--attacks", type=str, default="zealot")
    # zealot,cluster,starve
    ap.add_argument("--attack-frac", type=float, default=0)
    ap.add_argument("--bad-sites", type=str, default="14,17,22, 27,19")
    ap.add_argument("--zealot-tau-mult", type=float, default=20)
    ap.add_argument("--cluster-step", type=float, default=0.1)

    # sustained window threshold
    ap.add_argument("--sustain-L", type=int, default=50)

    # distributed mitigations
    ap.add_argument("--mit-info-wI", type=float, default=0.001) #0.1
    ap.add_argument("--sweep-wI", type=int, default=1, help="1: run the wI sweep in parallel; 0: run one wI value")
    ap.add_argument("--wI-values", type=str, default="1,0.5,0.3,0.2,0.1,0.01", help="comma-separated wI values for the sweep")
    ap.add_argument("--parallel-workers", type=int, default=5, help="maximum parallel wI cases")
    ap.add_argument("--mit-avoid-inf", type=float, default=1)
    ap.add_argument("--mit-mask-mu", type=float, default=1) #0.2
    ap.add_argument("--mit-eta-repel", type=float, default=0.00) #0.002

    # Animation
    ap.add_argument("--animate", type=int, default=0)
    ap.add_argument("--anim-interval", type=int, default=40)
    ap.add_argument("--anim-fps", type=int, default=25)
    ap.add_argument("--anim-dpi", type=int, default=140)
    ap.add_argument("--anim-writer", type=str, default="ffmpeg")

    # Pretty visuals
    ap.add_argument("--pretty", type=int, default=1, help="1 prettier visuals, 0 baseline")

    args = ap.parse_args()

    # 2. Build the config object (Cfg)
    cfg = Cfg(N=args.N, S=args.S, m=args.m, T=args.ticks, runs=args.runs, seed0=args.seed,
              arena=(args.arena_w, args.arena_h), nbr_stride=args.nbr_stride, outdir=args.outdir,
              cap_each=args.cap, pretty=bool(args.pretty))
    if args.R is not None: cfg.R = args.R
    if args.band_frac is not None: cfg.band_frac = args.band_frac
    if args.lam is not None: cfg.lam = args.lam
    if args.beta is not None: cfg.beta = args.beta
    if args.Q_start_frac is not None: cfg.Q_start_frac = args.Q_start_frac
    if args.Q_stop_frac  is not None: cfg.Q_stop_frac  = args.Q_stop_frac
    if args.gamma_release is not None: cfg.gamma_release = args.gamma_release
    if args.refr is not None: cfg.refr_after_release = args.refr
    cfg.plots = not args.no_plots


    # 3. Fill in sub-configs: controller, SIR, attacks, mitigations
    # controller
    cfg.lock_after_Tstar = bool(args.lock_after_tstar)
    cfg.lock_margin_low = args.lock_margin_low
    cfg.lock_margin_high = args.lock_margin_high
    cfg.lock_grace = args.lock_grace
    cfg.core_size = args.core_size
    cfg.force_release_high = args.force_release_high
    cfg.kappa_admit = args.kappa_admit
    cfg.kappa_release = args.kappa_release
    cfg.bias_reassign_to_under = args.bias_reassign_to_under

    # SIR
    cfg.sir_on = bool(args.sir_on)
    cfg.sir_beta = float(args.sir_beta)
    cfg.sir_gamma = float(args.sir_gamma)
    cfg.sir_init_I = int(args.sir_init_I)

    # attacks
    cfg.attacks = parse_attacks(args.attacks)
    cfg.attack_frac = float(args.attack_frac)
    cfg.bad_sites = parse_list_of_ints(args.bad_sites) or (7,)
    cfg.zealot_tau_mult = float(args.zealot_tau_mult)
    cfg.cluster_step = float(args.cluster_step)

    # sustained L
    cfg.sustain_L = int(args.sustain_L)

    # mitigations
    cfg.mit_info_wI = float(args.mit_info_wI)
    cfg.mit_avoid_inf = float(args.mit_avoid_inf)
    cfg.mit_mask_mu = float(args.mit_mask_mu)
    cfg.mit_eta_repel = float(args.mit_eta_repel)

    # animation flags
    cfg.animate = bool(args.animate)
    cfg.anim_interval = int(args.anim_interval)
    cfg.anim_fps = int(args.anim_fps)
    cfg.anim_dpi = int(args.anim_dpi)
    cfg.anim_writer = str(args.anim_writer)
    
    # Optional quality description from CLI:
    q_cli = parse_q_desc(args.q_desc, cfg.S)
    if q_cli is not None:
        cfg.q_desc = q_cli
   
    # 4. Print core simulation parameters
    print("\n=== Core Simulation Parameters ===")
    print(f"N={cfg.N}, S={cfg.S}, m={cfg.m}, T={cfg.T}, runs={cfg.runs}")
    print(f"SIR: on={cfg.sir_on}, beta={cfg.sir_beta}, "
          f"gamma={cfg.sir_gamma}, init_I={cfg.sir_init_I}")
    print(f"Attacks: {cfg.attacks}")
    print(f"Bad sites: {cfg.bad_sites}")
    print(f"Zealot tau multiplier: {cfg.zealot_tau_mult}")
    print(f"Other defenses held fixed: avoid={cfg.mit_avoid_inf}, "
          f"mask={cfg.mit_mask_mu}, repel={cfg.mit_eta_repel}")
    print("==================================\n")

    # 5. Either run the requested parallel wI sweep, or the original single case.
    if bool(args.sweep_wI):
        wi_values = parse_list_of_floats(args.wI_values)
        if not wi_values:
            raise ValueError("--wI-values must contain at least one value")
        if any((w < 0.0 or w > 1.0) for w in wi_values):
            raise ValueError("Every wI value must lie in [0,1]")

        root_outdir = ensure_dir(cfg.outdir)
        cpu_cap = os.cpu_count() or 1
        max_workers = max(1, min(int(args.parallel_workers), len(wi_values), cpu_cap))

        print(f"Running wI values in parallel: {wi_values}")
        print(f"Parallel workers: {max_workers}")
        print("The same seed sequence is used for every wI value.\n")

        summaries = []
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futures = {
                ex.submit(run_one_wi_case, cfg, wI, root_outdir): wI
                for wI in wi_values
            }
            for fut in as_completed(futures):
                wI = futures[fut]
                try:
                    summaries.append(fut.result())
                except Exception as exc:
                    print(f"[wI={wI:g}] FAILED: {exc}")
                    raise

        summary_df = pd.DataFrame(summaries).sort_values("wI", ascending=False).reset_index(drop=True)
        summary_csv = os.path.join(root_outdir, "wI_sweep_summary.csv")
        summary_df.to_csv(summary_csv, index=False)

        # A compact CSV with only the main quantities for manuscript inspection.
        compact_cols = [
            "wI",
            "acc_m_mean", "acc_m_lo", "acc_m_hi",
            "jaccard_mean", "jaccard_lo", "jaccard_hi",
            "filled_by_T_mean", "filled_by_T_lo", "filled_by_T_hi",
            "Tstar_mean", "Tstar_lo", "Tstar_hi",
            "t_first_low_success_mean", "t_first_low_success_lo", "t_first_low_success_hi",
            "sum_final_mean", "sum_final_lo", "sum_final_hi",
            "all_low_cov_frac_postT_mean", "all_low_cov_frac_postT_lo", "all_low_cov_frac_postT_hi",
            "bad_auc_mean", "bad_auc_lo", "bad_auc_hi",
            "bad_peak_mean", "bad_peak_lo", "bad_peak_hi",
            "bad_final_mean", "bad_final_lo", "bad_final_hi",
            "peak_I_mean", "peak_I_lo", "peak_I_hi",
            "peak_I_frac_mean", "peak_I_frac_lo", "peak_I_frac_hi",
            "final_I_mean", "final_I_lo", "final_I_hi",
            "final_I_frac_mean", "final_I_frac_lo", "final_I_frac_hi",
            "ever_infected_final_mean", "ever_infected_final_lo", "ever_infected_final_hi",
            "ever_infected_frac_final_mean", "ever_infected_frac_final_lo", "ever_infected_frac_final_hi",
            "F_inf_mean", "F_inf_lo", "F_inf_hi",
        ]
        compact_df = summary_df[[c for c in compact_cols if c in summary_df.columns]]
        compact_csv = os.path.join(root_outdir, "wI_key_metrics.csv")
        compact_df.to_csv(compact_csv, index=False)

        print_wi_sweep_summary(summary_df)
        print(f"[saved] {summary_csv}")
        print(f"[saved] {compact_csv}")
        print("Each wI case also has its own goal_metrics_per_run.csv and parameter file.")

    else:
        # Original one-case behavior.
        print(f"Single-case defense: wI={cfg.mit_info_wI}")
        runs, df, Cstack, Ustack, sir_list = run_suite(cfg)
        outdir_abs = ensure_dir(cfg.outdir)

        param_path = os.path.join(outdir_abs, "simulation_parameters.txt")
        with open(param_path, "w", encoding="utf-8") as f:
            f.write("=== Core Simulation Parameters ===\n")
            f.write(f"N={cfg.N}, S={cfg.S}, m={cfg.m}, T={cfg.T}, runs={cfg.runs}\n")
            f.write(f"SIR: on={cfg.sir_on}, beta={cfg.sir_beta}, gamma={cfg.sir_gamma}, init_I={cfg.sir_init_I}\n")
            f.write(f"Attacks: {cfg.attacks}\n")
            f.write(f"Bad sites: {cfg.bad_sites}\n")
            f.write(f"Zealot tau multiplier: {cfg.zealot_tau_mult}\n")
            f.write(
                f"Defense: wI={cfg.mit_info_wI}, avoid={cfg.mit_avoid_inf}, "
                f"mask={cfg.mit_mask_mu}, repel={cfg.mit_eta_repel}\n"
            )

        if cfg.plots:
            plot_overlays_with_ci(Cstack, Ustack, cfg, outdir_abs)
            plot_sir_curves(sir_list, cfg, outdir_abs)

        csv_path = os.path.join(outdir_abs, "goal_metrics_per_run.csv")
        df.to_csv(csv_path, index=False)
        print_goal_ensemble(df)

        if cfg.animate:
            anim_path = os.path.join(outdir_abs, "abm_first_run.mp4")
            make_animation(cfg, runs[0], anim_path)

if __name__ == "__main__":
    if "DISPLAY" not in os.environ:
        matplotlib.use("Agg")
    main()
