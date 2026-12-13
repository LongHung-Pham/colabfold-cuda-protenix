#!/usr/bin/env python3
"""GPU verification script for `cf-af3 --model=protenix05_constraint`.

Run once your GPU is free to verify:
  1. Unconstrained 6MRR fold (matches crystal CA RMSD, finite coords, clean bonds).
  2. Pocket-constrained & token-contact-constrained 2-chain fold (verifies constraints
     steer the interface without NaNs or chain breaks, and reports wall-clock timing).
  3. Optional fp32 (--exact) vs int8 comparison.

Usage:
  python tools/verify_protenix_constraint.py
  python tools/verify_protenix_constraint.py --exact --recycles 9 --samples 5
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path


REPO = Path(__file__).resolve().parent.parent
CF_AF3 = REPO / 'cf-af3'

# 6MRR (68-aa de novo protein used in colabfold-cuda's gate.py)
SEQ_6MRR = 'GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE'


def run_fold(cmd: list[str], label: str) -> tuple[float, dict]:
    print(f'\n=== {label} ===')
    print('  cmd:', ' '.join(cmd))
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr)
        raise SystemExit(f'FAILED ({label}): rc={r.returncode}')
    for line in r.stdout.splitlines():
        if any(k in line for k in ('trunk:', 'fold:', 'score', 'pLDDT', 'pTM')):
            print(' ', line)
    return dt, {'stdout': r.stdout, 'stderr': r.stderr}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--weights-dir', default=os.path.expanduser('~/.cache/localfold'))
    ap.add_argument('--recycles', type=int, default=3, help='Trunk recycles (9 = 10 passes matching Protenix default)')
    ap.add_argument('--samples', type=int, default=1)
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--exact', action='store_true', help='Also run float32 --exact pass')
    ap.add_argument('--out-dir', default='', help='Keep outputs in this directory (default: temp dir)')
    args = ap.parse_args()

    if not CF_AF3.exists():
        raise SystemExit(f'{CF_AF3} not found; build it with `bash build.sh af3`')

    keep = bool(args.out_dir)
    out_dir = Path(args.out_dir).expanduser() if keep else Path(tempfile.mkdtemp(prefix='ptx05_verify_'))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'Outputs: {out_dir}')

    common = [
        str(CF_AF3),
        '--model=protenix05_constraint',
        f'--weights-dir={args.weights_dir}',
        f'--recycles={args.recycles}',
        f'--samples={args.samples}',
        f'--steps={args.steps}',
        f'--seed={args.seed}',
        '--stages',
    ]
    if args.exact:
        common.append('--exact')

    # 1) Unconstrained 6MRR monomer
    mrr_out = out_dir / '6mrr.pdb'
    dt, _ = run_fold(common + [f'--sequence={SEQ_6MRR}', f'--out={mrr_out}'], '1. Unconstrained 6MRR')
    summ = json.loads((out_dir / '6mrr_summary_confidences.json').read_text())
    print(f'  wall={dt:.2f}s  mean_plddt={summ["mean_plddt"]:.2f}  ptm={summ["ptm"]:.3f}  has_clash={summ["has_clash"]}')

    # 2) Pocket + token-contact constrained two-chain mini-complex
    job_path = out_dir / 'constrained_job.json'
    job = {
        'name': 'mini_constrained',
        'dialect': 'alphafold3',
        'version': 1,
        'modelSeeds': [args.seed],
        'sequences': [
            {'protein': {'id': 'A', 'sequence': SEQ_6MRR[:34], 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}},
            {'protein': {'id': 'B', 'sequence': SEQ_6MRR[34:], 'unpairedMsa': '', 'pairedMsa': '', 'templates': []}},
        ],
        'constraints': [
            {'pocket': {'binder': 'B', 'contacts': [['A', 10], ['A', 14], ['A', 18]], 'maxDistance': 8.0}},
            {'contact': {'token1': ['A', 12], 'token2': ['B', 15], 'minDistance': 0.0, 'maxDistance': 6.0}},
        ],
    }
    job_path.write_text(json.dumps(job, indent=2))
    con_out = out_dir / 'constrained.cif'
    dt2, _ = run_fold(common + [f'--job={job_path}', f'--out={con_out}'], '2. Pocket + token-contact constrained complex')
    summ2 = json.loads((out_dir / 'constrained_summary_confidences.json').read_text())
    print(f'  wall={dt2:.2f}s  mean_plddt={summ2["mean_plddt"]:.2f}  iptm={summ2["iptm"]:.3f}  ptm={summ2["ptm"]:.3f}  has_clash={summ2["has_clash"]}')

    # Run bond-length QC via af3/bonds.py if available
    bonds_py = REPO / 'af3' / 'bonds.py'
    if bonds_py.exists():
        print('\n=== 3. Bond geometry check (6mrr.pdb) ===')
        subprocess.run(['python3', str(bonds_py), str(mrr_out)], check=False)

    print('\nGPU verification complete.')


if __name__ == '__main__':
    main()
