"""Parameters of the 50-robot study in the Robotarium simulator.

The three models are M0 (nominal), M1 (attack) and M2 (attack with defense). In M1 and M2 one robot is
infected at the start, and infected robots run the zealot and starvation attacks.

The runner fixes the rest of the setup. There are 50 robots in a 7.16 x 4.47 m arena and four sites with
qualities 0.99, 0.94, 0.60 (common) and 0.30 (undesired). Each site has a desired capacity of 20 robots and
an allocation band of 18 to 22 robots. A run lasts 3000 time steps of 0.165 s. All other parameters keep
the defaults of agent_based/abm.py.
"""
import dataclasses

R = 1.4                       # communication radius in m
BETA_I = 2e-3                 # infection probability per infected neighbor per time step
GAMMA_I = 7e-4                # recovery probability per time step
SEEDS = list(range(4000, 4020))
SUCCESS_LOW = 18              # a run succeeds if both desired sites average at least 18 robots over the second half

# Decision parameters. lam is the recruitment rate and beta the cross-inhibition rate. qstart and qstop are the
# quorum opening and closing thresholds in robots. With kappa_admit = 0 and bias_reassign_to_under = 0.4 the
# commitment probability toward a locally underfilled desired site is multiplied by 0.4. Once the stabilization
# locks are on, a robot at a site with at least 21 committed robots is released with probability 0.002 or more
# per time step.
DECISION = dict(qstart=1, qstop=0, lam=.3, beta=.04, kappa_admit=0., bias_reassign_to_under=.4,
                H_stable=1, lock_grace=1, lock_margin_low=0, nbr_stride=1, force_release_high=0.002)

# Defense in M2. The fields are w_I (information discounting), alpha_avoid and mu (transmission mitigation)
# and eta_rep (repulsive motion of susceptible robots).
DEFENSE = dict(mit_info_wI=.1, mit_avoid_inf=1., mit_mask_mu=.2, mit_eta_repel=.006)

MODELS = ('m0', 'm1', 'm2')
NAMES = {'m0': 'M0 nominal', 'm1': 'M1 attack', 'm2': 'M2 defense'}


def build(model):
    """Return the runner module and the configuration for model m0, m1 or m2."""
    import runner as sim
    ch = dict(DECISION, radius_factor=R/sim.RADIUS)
    if model == 'm0':
        cfg = sim.config('clean', ch)
    elif model in ('m1', 'm2'):
        cfg = sim.config('attacked', ch, BETA_I, attacks=('zealot', 'starve'),
                         mit_override=DEFENSE if model == 'm2' else None)
        cfg = dataclasses.replace(cfg, sir_gamma=GAMMA_I)
    else:
        raise ValueError(f'unknown model {model}')
    assert abs(cfg.R-R) < 1e-9
    return sim, cfg
