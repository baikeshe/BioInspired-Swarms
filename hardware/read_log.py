"""Read the result that a Robotarium script prints into its log and save it as an npz file.

    python read_log.py log.txt

The npz file holds the same arrays as the result_*.npz file of the experiment scripts, for example
counts     committed robots per site, in the column order site 1, site 2, site 4, site 3
sir        numbers of susceptible, infected and recovered robots
state      per robot the values y (committed), k (site), s (advocated site), I (infected) and R (recovered)
poses      robot poses x, y and heading
"""
import base64
import io
import sys
from pathlib import Path

import numpy as np


def read_block(log):
    """Return the case name, the seed and the npz bytes stored in a log."""
    lines = Path(log).read_text(errors='replace').splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('BEGIN_RESULT_NPZ_BASE64'))
    end = next(i for i in range(start, len(lines)) if lines[i].startswith('END_RESULT_NPZ_BASE64'))
    head = lines[start].split()
    case, seed, n = head[1], head[3], int(head[5])
    b64 = ''.join(line.strip() for line in lines[start+1:end])
    if len(b64) != n:
        raise ValueError(f'the result block has {len(b64)} characters and should have {n}')
    return case, seed, base64.b64decode(b64)


def main():
    log = Path(sys.argv[1])
    case, seed, data = read_block(log)
    out = log.with_suffix('.npz')
    if out.exists():
        raise FileExistsError(out)
    out.write_bytes(data)
    with np.load(io.BytesIO(data)) as z:
        counts, sir = z['counts'], z['sir']
    half = counts[len(counts)//2:]
    print(f'{case} seed {seed} with {len(counts)} time steps, saved to {out}')
    print(f'Final counts at sites 1 to 4 are {counts[-1, 0]}, {counts[-1, 1]}, {counts[-1, 3]} and {counts[-1, 2]}.')
    print(f'Second-half means at sites 1 and 2 are {half[:, 0].mean():.2f} and {half[:, 1].mean():.2f}.')
    print(f'{int(sir[:, 1:].sum(1).max())} robots were infected at least once.')


if __name__ == '__main__':
    main()
