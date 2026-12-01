"""Run the 50-robot study in the Robotarium simulator and print the results.

    python run_experiments.py                              # 3 models x 20 seeds into results_rerun/
    python run_experiments.py --models m2 --seeds 4007     # a single run
    python run_experiments.py --summary results_rerun      # print the summary of finished runs
    python run_experiments.py --summary ../data/simulation # print the summary of the runs from the paper

Each run saves <out>/<model>_seed<seed>.npz with two arrays for every time step. counts holds the robots
committed to each site in the column order site 1, site 2, site 4, site 3. sir holds the numbers of
susceptible, infected and recovered robots. A short JSON summary is saved next to it. Runs that already exist
are skipped. Each new run is compared with the matching run from the paper in data/simulation/ and the
script prints whether the two are identical.

Runs go in parallel, 8 at a time by default. Use --workers to change this.
"""
from pathlib import Path
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config as C

PAPER_RESULTS = HERE.parent/'data'/'simulation'


def summarize(model, seed, counts, sir, extra=None):
    half = counts[len(counts)//2:]
    site1, site2 = float(half[:, 0].mean()), float(half[:, 1].mean())
    final = counts[-1]
    return dict(model=model, seed=seed,
                success=bool(site1 >= C.SUCCESS_LOW and site2 >= C.SUCCESS_LOW),
                second_half_mean_site1=round(site1, 3), second_half_mean_site2=round(site2, 3),
                final_counts_site1_site2_site3_site4=[int(final[0]), int(final[1]), int(final[3]), int(final[2])],
                ever_infected=int(sir[:, 1:].sum(1).max()), peak_infected=int(sir[:, 1].max()),
                infected_at_end=int(sir[-1, 1]), **(extra or {}))


def run(model, seed, out):
    stem = out/f'{model}_seed{seed}'
    if stem.with_suffix('.json').exists():
        return json.loads(stem.with_suffix('.json').read_text()), 'already done'
    sim, cfg = C.build(model)
    start = time.monotonic()
    metric, rec = sim.run_one(seed, cfg)
    counts, sir = rec['counts'], rec['sir']
    np.savez_compressed(stem.with_suffix('.npz'), counts=counts, sir=sir)
    extra = dict(mean_neighbors=round(metric['mean_neighbors'], 3), collisions=metric['collisions'],
                 minutes=round((time.monotonic()-start)/60, 1))
    s = summarize(model, seed, counts, sir, extra)
    stem.with_suffix('.json').write_text(json.dumps(s, indent=2))
    ref = PAPER_RESULTS/f'{model}_seed{seed}.npz'
    note = ''
    if ref.exists() and out.resolve() != PAPER_RESULTS.resolve():
        z = np.load(ref)
        same = np.array_equal(z['counts'], counts) and np.array_equal(z['sir'], sir)
        note = 'identical to the paper run' if same else 'differs from the paper run'
    return s, note


def print_summary(folder):
    print(f'\nSummary of the runs in {folder}')
    for model in C.MODELS:
        files = sorted(folder.glob(f'{model}_seed*.json'))
        if not files:
            continue
        runs = [json.loads(f.read_text()) for f in files]
        ever = [r['ever_infected'] for r in runs]
        line = f'{C.NAMES[model]:12s} {sum(r["success"] for r in runs)} of {len(runs)} runs successful'
        if model != 'm0':
            sir = np.array([np.load(f.with_suffix('.npz'))['sir'][:, 1] for f in files], float)
            mean = sir.mean(0)
            line += (f', median robots ever infected {np.median(ever):g}, mean infected peaks at {mean.max():.1f}'
                     f' at {mean.argmax()*0.165:.0f} s')
        print(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', nargs='+', default=list(C.MODELS), choices=C.MODELS)
    ap.add_argument('--seeds', nargs='+', type=int, default=C.SEEDS)
    ap.add_argument('--out', type=Path, default=HERE/'results_rerun')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--summary', type=Path, help='only print the summary of the runs in this folder')
    a = ap.parse_args()
    if a.summary:
        print_summary(a.summary)
        return
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(m, s) for m in a.models for s in a.seeds]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(run, m, s, a.out) for m, s in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            s, note = f.result()
            print(f'[{i}/{len(jobs)}] {s["model"]} seed {s["seed"]}  success {s["success"]}  '
                  f'sites 1 and 2 hold {s["second_half_mean_site1"]:.1f} and {s["second_half_mean_site2"]:.1f}  '
                  f'ever infected {s["ever_infected"]}  {note}', flush=True)
    print_summary(a.out)


if __name__ == '__main__':
    main()
