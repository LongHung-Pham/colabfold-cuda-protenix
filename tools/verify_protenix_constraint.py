#!/usr/bin/env python3
"""GPU verification script for `cf-af3 --model=protenix05_constraint`.

Run once your GPU is free to verify:
  1. Unconstrained 6MRR fold (finite coords, bond geometry via `af3/bonds.py`,
     and crystal CA RMSD via `af3/score.py` when `fixtures/6mrr-crystal.pdb` exists).
  2. Pocket-constrained & token-contact-constrained 2-chain fold (finite coords,
     no chain breaks, bond geometry via `af3/bonds.py` on PDB-converted coords
     since `bonds.py` parses PDB only, `A:12`–`B:15` contact distance, pocket
     distances from chain `B` to `A:10, 14, 18`, and wall-clock timing).
  3. `--exact` runs in float32 compute mode instead of default fast mixed-precision;
     `--compare-exact` runs both default fast and `--exact` float32 compute passes
     (using the weights in `--weights-dir`) and compares metrics.

Usage:
  python tools/verify_protenix_constraint.py
  python tools/verify_protenix_constraint.py --exact --recycles 9 --samples 5
  python tools/verify_protenix_constraint.py --compare-exact
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path


REPO = Path(__file__).resolve().parent.parent
CF_AF3 = REPO / 'cf-af3'
BONDS_PY = REPO / 'af3' / 'bonds.py'
SCORE_PY = REPO / 'af3' / 'score.py'
CRYSTAL_6MRR = REPO / 'fixtures' / '6mrr-crystal.pdb'

# 6MRR (68-aa de novo protein used in colabfold-cuda's gate.py)
SEQ_6MRR = 'GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE'


@dataclass
class Atom:
    group: str
    serial: int
    atom_name: str
    res_name: str
    chain: str
    res_seq: int
    x: float
    y: float
    z: float
    element: str


def _dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _is_heavy(atom: Atom) -> bool:
    elem = atom.element.strip().upper()
    if elem:
        return elem not in ('H', 'D')
    return not atom.atom_name.strip().upper().startswith(('H', 'D'))


def parse_pdb_atoms(path: Path) -> list[Atom]:
    """Parse ATOM/HETATM records from the first model of a PDB file."""
    atoms: list[Atom] = []
    for line in path.read_text().splitlines():
        if line.startswith('ENDMDL') and atoms:
            break
        if not (line.startswith('ATOM') or line.startswith('HETATM')):
            continue
        group = line[:6].strip()
        serial = int(line[6:11].strip() or '0')
        atom_name = line[12:16].strip()
        res_name = line[17:20].strip()
        chain = line[21:22].strip()
        res_seq = int(line[22:26].strip())
        x = float(line[30:38].strip())
        y = float(line[38:46].strip())
        z = float(line[46:54].strip())
        element = line[76:78].strip() if len(line) >= 78 else ''
        atoms.append(Atom(group, serial, atom_name, res_name, chain, res_seq, x, y, z, element))
    return atoms


def _cif_tokens(line: str) -> list[str]:
    out: list[str] = []
    for tok in re.findall(r"'[^']*'|\"[^\"]*\"|\S+", line):
        if len(tok) >= 2 and ((tok[0] == "'" and tok[-1] == "'") or (tok[0] == '"' and tok[-1] == '"')):
            out.append(tok[1:-1])
        else:
            out.append(tok)
    return out


def parse_cif_atoms(path: Path) -> list[Atom]:
    """Parse `_atom_site.` records (first model) from an mmCIF file using stdlib only."""
    lines = path.read_text().splitlines()
    atoms: list[Atom] = []
    i = 0
    while i < len(lines):
        if lines[i].strip() != 'loop_':
            i += 1
            continue
        i += 1
        cols: list[str] = []
        while i < len(lines) and lines[i].strip().startswith('_'):
            cols.append(lines[i].strip().split()[0])
            i += 1
        if not cols or not cols[0].startswith('_atom_site.'):
            continue
        col_idx = {c[len('_atom_site.'):]: idx for idx, c in enumerate(cols)}
        required = ('Cartn_x', 'Cartn_y', 'Cartn_z')
        if any(k not in col_idx for k in required):
            raise ValueError(f'{path} _atom_site loop missing Cartn_x/y/z columns')

        def get(row: list[str], *keys: str, default: str = '') -> str:
            for k in keys:
                idx = col_idx.get(k)
                if idx is not None and idx < len(row) and row[idx] not in ('.', '?'):
                    return row[idx]
            return default

        first_model: str | None = None
        while i < len(lines):
            s = lines[i].strip()
            if not s or s.startswith('#') or s == 'loop_' or s.startswith('data_') or s.startswith('_'):
                break
            row = _cif_tokens(s)
            if len(row) == len(cols):
                model_num = get(row, 'pdbx_PDB_model_num', default='1')
                if first_model is None:
                    first_model = model_num
                if model_num == first_model:
                    atoms.append(Atom(
                        group=get(row, 'group_PDB', default='ATOM'),
                        serial=int(get(row, 'id', default=str(len(atoms) + 1))),
                        atom_name=get(row, 'label_atom_id', 'auth_atom_id'),
                        res_name=get(row, 'label_comp_id', 'auth_comp_id'),
                        chain=get(row, 'auth_asym_id', 'label_asym_id'),
                        res_seq=int(get(row, 'auth_seq_id', 'label_seq_id')),
                        x=float(get(row, 'Cartn_x')),
                        y=float(get(row, 'Cartn_y')),
                        z=float(get(row, 'Cartn_z')),
                        element=get(row, 'type_symbol'),
                    ))
            i += 1
        break
    return atoms


def write_pdb_from_atoms(atoms: list[Atom], path: Path) -> None:
    """Write standard PDB ATOM/HETATM lines (used to pass mmCIF coords to `af3/bonds.py`)."""
    lines: list[str] = []
    for idx, a in enumerate(atoms, 1):
        rec = 'HETATM' if a.group == 'HETATM' else 'ATOM'
        aname = f' {a.atom_name:<3}' if len(a.atom_name) < 4 else a.atom_name[:4]
        elem = (a.element or a.atom_name[:1]).strip()[:2]
        lines.append(
            f'{rec:<6}{idx % 100000:5d} {aname:<4} {a.res_name[:3]:>3} {a.chain[:1] or "A":1}'
            f'{a.res_seq:4d}    {a.x:8.3f}{a.y:8.3f}{a.z:8.3f}  1.00  0.00          {elem:>2}\n'
        )
    lines.append('END\n')
    path.write_text(''.join(lines))


def assert_finite_atoms(atoms: list[Atom], label: str) -> None:
    if not atoms:
        raise AssertionError(f'{label}: parsed 0 atoms')
    bad = [
        a for a in atoms
        if not (math.isfinite(a.x) and math.isfinite(a.y) and math.isfinite(a.z))
    ]
    if bad:
        raise AssertionError(f'{label}: found {len(bad)} non-finite atom coordinates (first: {bad[0]})')
    print(f'  coords OK ({label}): {len(atoms)} atoms, all finite')


def check_constrained_geometry(atoms: list[Atom]) -> dict[str, float]:
    """Verify contact/pocket distances and chain continuity on the 2-chain complex."""
    by_chain_res: dict[tuple[str, int], list[Atom]] = {}
    ca_by_chain: dict[str, dict[int, tuple[float, float, float]]] = {}
    for a in atoms:
        by_chain_res.setdefault((a.chain, a.res_seq), []).append(a)
        if a.atom_name == 'CA':
            ca_by_chain.setdefault(a.chain, {})[a.res_seq] = (a.x, a.y, a.z)

    def rep_coord(chain: str, res: int) -> tuple[str, tuple[float, float, float]]:
        res_atoms = by_chain_res.get((chain, res), [])
        if not res_atoms:
            raise AssertionError(f'missing residue {chain}:{res}')
        by_name = {a.atom_name: (a.x, a.y, a.z) for a in res_atoms}
        for name in ('CA', 'CB'):
            if name in by_name:
                return name, by_name[name]
        heavy = [a for a in res_atoms if _is_heavy(a)] or res_atoms
        return heavy[0].atom_name, (heavy[0].x, heavy[0].y, heavy[0].z)

    def min_heavy_dist(group_a: list[Atom], group_b: list[Atom]) -> float:
        ha = [a for a in group_a if _is_heavy(a)] or group_a
        hb = [b for b in group_b if _is_heavy(b)] or group_b
        return min(_dist((a.x, a.y, a.z), (b.x, b.y, b.z)) for a in ha for b in hb)

    # Chain continuity check (no chain breaks)
    for chain in ('A', 'B'):
        cas = ca_by_chain.get(chain, {})
        seq_ids = sorted(cas)
        if len(seq_ids) < 2:
            raise AssertionError(f'chain {chain} has too few CA atoms ({len(seq_ids)})')
        steps = [_dist(cas[seq_ids[i]], cas[seq_ids[i + 1]]) for i in range(len(seq_ids) - 1)]
        max_step = max(steps)
        if not math.isfinite(max_step) or max_step > 5.0:
            raise AssertionError(f'chain {chain} break detected: max CA-CA step = {max_step:.3f} A')
        print(f'  chain {chain} continuity: {len(seq_ids)} CA atoms, max CA-CA step = {max_step:.3f} A')

    # Token contact: A:12 <-> B:15 (maxDistance=6.0)
    n1, c1 = rep_coord('A', 12)
    n2, c2 = rep_coord('B', 15)
    contact_rep = _dist(c1, c2)
    contact_min_heavy = min_heavy_dist(by_chain_res[('A', 12)], by_chain_res[('B', 15)])
    if not (math.isfinite(contact_rep) and 0.5 <= contact_rep <= 50.0):
        raise AssertionError(f'unreasonable contact {n1}(A:12)-{n2}(B:15) distance: {contact_rep}')
    if not (math.isfinite(contact_min_heavy) and 0.5 <= contact_min_heavy <= 50.0):
        raise AssertionError(f'unreasonable contact A:12-B:15 min heavy-atom distance: {contact_min_heavy}')
    print(f'  contact A:12<->B:15: {n1}-{n2}={contact_rep:.2f} A, min_heavy={contact_min_heavy:.2f} A')

    # Pocket: binder B <-> A:10, A:14, A:18 (maxDistance=8.0)
    chain_b_atoms = [a for a in atoms if a.chain == 'B']
    chain_b_cas = [a for a in chain_b_atoms if a.atom_name == 'CA']
    if not chain_b_atoms:
        raise AssertionError('missing chain B atoms')
    pocket_min_heavy: dict[int, float] = {}
    for res_id in (10, 14, 18):
        res_atoms = by_chain_res.get(('A', res_id), [])
        if not res_atoms:
            raise AssertionError(f'missing pocket residue A:{res_id}')
        d_heavy = min_heavy_dist(res_atoms, chain_b_atoms)
        if not (math.isfinite(d_heavy) and 0.5 <= d_heavy <= 50.0):
            raise AssertionError(f'unreasonable pocket A:{res_id}<->B min heavy-atom distance: {d_heavy}')
        pocket_min_heavy[res_id] = d_heavy
        res_ca = [a for a in res_atoms if a.atom_name == 'CA']
        if res_ca and chain_b_cas:
            d_ca = min(_dist((res_ca[0].x, res_ca[0].y, res_ca[0].z), (b.x, b.y, b.z)) for b in chain_b_cas)
            print(f'  pocket A:{res_id}<->B: min_heavy={d_heavy:.2f} A, min_CA={d_ca:.2f} A')
        else:
            print(f'  pocket A:{res_id}<->B: min_heavy={d_heavy:.2f} A')

    return {
        'contact_rep': contact_rep,
        'contact_min_heavy': contact_min_heavy,
        'pocket_max_min_heavy': max(pocket_min_heavy.values()),
    }


def run_bonds_check(pdb_path: Path, label: str) -> None:
    if not BONDS_PY.exists():
        print(f'  skip bonds.py ({BONDS_PY} not found)')
        return
    r = subprocess.run([sys.executable, str(BONDS_PY), str(pdb_path)], capture_output=True, text=True, check=True)
    report = r.stdout.strip()
    if not report:
        raise AssertionError(f'bonds.py produced empty output for {label}')
    if 'nan' in report.lower():
        raise AssertionError(f'bonds.py reported NaN for {label}: {report}')
    print(f'  bonds ({label}): {report}')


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


def run_verification_pass(args: argparse.Namespace, out_dir: Path, exact: bool, tag: str) -> dict[str, float | None]:
    out_dir.mkdir(parents=True, exist_ok=True)
    mode = 'fp32 compute (--exact)' if exact else 'fast mixed-precision (default)'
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
    if exact:
        common.append('--exact')

    # 1) Unconstrained 6MRR monomer
    mrr_out = out_dir / '6mrr.pdb'
    dt, _ = run_fold(common + [f'--sequence={SEQ_6MRR}', f'--out={mrr_out}'], f'1. Unconstrained 6MRR [{mode}]')
    summ = json.loads((out_dir / '6mrr_summary_confidences.json').read_text())
    print(f'  wall={dt:.2f}s  mean_plddt={summ["mean_plddt"]:.2f}  ptm={summ["ptm"]:.3f}  has_clash={summ["has_clash"]}')
    mrr_atoms = parse_pdb_atoms(mrr_out)
    assert_finite_atoms(mrr_atoms, f'6mrr.pdb ({tag})')

    mrr_rmsd: float | None = None
    if SCORE_PY.exists() and CRYSTAL_6MRR.exists():
        sr = subprocess.run(
            [sys.executable, str(SCORE_PY), str(mrr_out), str(CRYSTAL_6MRR)],
            capture_output=True, text=True, check=True,
        )
        score_line = sr.stdout.strip()
        print(f'  crystal score: {score_line}')
        m = re.search(r'CA RMSD ([\d.]+) A', score_line)
        if m:
            mrr_rmsd = float(m.group(1))
            if not math.isfinite(mrr_rmsd):
                raise AssertionError(f'non-finite 6MRR CA RMSD: {score_line}')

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
    dt2, _ = run_fold(common + [f'--job={job_path}', f'--out={con_out}'],
                      f'2. Pocket + token-contact constrained complex [{mode}]')
    summ2 = json.loads((out_dir / 'constrained_summary_confidences.json').read_text())
    print(f'  wall={dt2:.2f}s  mean_plddt={summ2["mean_plddt"]:.2f}  iptm={summ2["iptm"]:.3f}  ptm={summ2["ptm"]:.3f}  has_clash={summ2["has_clash"]}')

    con_atoms = parse_cif_atoms(con_out)
    assert_finite_atoms(con_atoms, f'constrained.cif ({tag})')
    geom = check_constrained_geometry(con_atoms)

    # 3) Bond-length QC via af3/bonds.py on both 6mrr.pdb and constrained.cif
    #    (af3/bonds.py only parses PDB records, so constrained.cif atoms are written to a temp PDB.)
    print(f'\n=== 3. Bond geometry checks [{mode}] ===')
    run_bonds_check(mrr_out, '6mrr.pdb')
    with tempfile.NamedTemporaryFile(mode='w', suffix='.pdb', prefix='ptx05_con_', delete=False) as tf:
        tmp_pdb = Path(tf.name)
    try:
        write_pdb_from_atoms(con_atoms, tmp_pdb)
        run_bonds_check(tmp_pdb, 'constrained.cif -> temp PDB')
    finally:
        tmp_pdb.unlink(missing_ok=True)

    return {
        'mrr_wall': dt,
        'mrr_plddt': float(summ['mean_plddt']),
        'mrr_ptm': float(summ['ptm']),
        'mrr_rmsd': mrr_rmsd,
        'con_wall': dt2,
        'con_plddt': float(summ2['mean_plddt']),
        'con_iptm': float(summ2['iptm']),
        'con_ptm': float(summ2['ptm']),
        'contact_rep': geom['contact_rep'],
        'contact_min_heavy': geom['contact_min_heavy'],
        'pocket_max_min_heavy': geom['pocket_max_min_heavy'],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--weights-dir', default=os.path.expanduser('~/.cache/localfold'))
    ap.add_argument('--recycles', type=int, default=3, help='Trunk recycles (9 = 10 passes matching Protenix default)')
    ap.add_argument('--samples', type=int, default=1)
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--exact', action='store_true', help='Run folds in float32 compute (--exact) mode instead of default fast mixed-precision')
    ap.add_argument('--compare-exact', action='store_true', help='Run both default fast and float32 compute (--exact) passes and compare')
    ap.add_argument('--out-dir', default='', help='Keep outputs in this directory (default: temp dir)')
    args = ap.parse_args()

    if not CF_AF3.exists():
        raise SystemExit(f'{CF_AF3} not found; build it with `bash build.sh af3`')

    keep = bool(args.out_dir)
    out_dir = Path(args.out_dir).expanduser() if keep else Path(tempfile.mkdtemp(prefix='ptx05_verify_'))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'Outputs: {out_dir}')

    if args.compare_exact:
        fast = run_verification_pass(args, out_dir / 'fast', exact=False, tag='fast')
        exact = run_verification_pass(args, out_dir / 'exact', exact=True, tag='exact')
        print('\n=== 4. fast vs float32 compute (--exact) comparison ===')
        for k in ('mrr_wall', 'mrr_plddt', 'mrr_ptm', 'mrr_rmsd',
                  'con_wall', 'con_plddt', 'con_iptm', 'con_ptm',
                  'contact_rep', 'contact_min_heavy', 'pocket_max_min_heavy'):
            fv, ev = fast[k], exact[k]
            if fv is not None and ev is not None:
                print(f'  {k:22s}: fast={fv:.3f}  exact={ev:.3f}  diff={ev - fv:+.3f}')
    else:
        run_verification_pass(args, out_dir, exact=args.exact, tag='exact' if args.exact else 'fast')

    print('\nGPU verification complete.')


if __name__ == '__main__':
    main()
