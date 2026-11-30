"""Decision and infection functions of the agent-based model, used by the Robotarium scripts.

The functions are copied from agent_based/abm.py without changes. Only the functions that the experiment calls
are included, so this file needs numpy alone. The Robotarium servers provide numpy, matplotlib and cvxopt.

Functions: Cfg, _cell_coords, build_neighbor_lists, D_of_q, attacker_mask, init_env, local_stats_from_lists,
update_open, shortlist, sir_step, adoption, inhibition, commit_soft_local, release_soft_local.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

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
    anim_dpi: int = 180        # dots per inch for animation
    anim_writer: str = "ffmpeg" # writer to use for animation
    outdir: str = ".data/figs"  # output directory for figures and animations
    # Pretty visuals toggle
    pretty: bool = True

def _cell_coords(pos: np.ndarray, arena: Tuple[float, float], cell: float) -> Tuple[np.ndarray, int, int]:
    W, H = arena                                # width, height
    nx = max(1, int(np.ceil(W / cell)))
    ny = max(1, int(np.ceil(H / cell)))
    x = np.clip((pos[:, 0] / cell).astype(int), 0, nx - 1)
    y = np.clip((pos[:, 1] / cell).astype(int), 0, ny - 1)
    return np.stack([x, y], axis=1), nx, ny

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

def update_open(open_flag, supp, Qs, Qp):   # when the support crosses the thresholds, we update the open_flag accordingly. One site is open only if its support is >= Qs; closed if <= Qp; otherwise remains unchanged.
    start = supp >= Qs
    stop  = supp <= Qp                      # Qs and Qp define a hysteresis band. This avoids rapid flip-flopping near a single threshold.
    return np.where(start, True, np.where(stop, False, open_flag))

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
