"""Sections 4.8-4.10 runner. Scientific work remains in src.tabular.

Stages run in a fixed order, each gated on the previous one:
imbalance (4.8) -> final (4.9) -> ablation (4.10) -> holdout (4.10).
Rerunning a command resumes from the units already saved.
"""
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['OPENBLAS_CORETYPE'] = 'Cooperlake'
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

from src import tabular as t  # noqa: E402

DEVELOPMENT_STAGES = ('imbalance', 'final', 'ablation')


def show(stage, result):
    for name, table in result.items():
        if name in ('tabular_imbalance_selection.csv', 'tabular_holdout.csv'):
            print(table.to_string(index=False))
        elif name == 'tabular_ablation_cv.csv':
            rows = table.loc[table.fold.ne('mean') & ~table.same_as_a0.astype(bool)]
            print(rows.groupby('row', sort=False)[['f1_macro', 'roc_auc', 'delta_f1_vs_a0', 'delta_auc_vs_a0']]
                  .mean().to_string())
            print(table.loc[table.fold.eq('mean'), ['row', 'delta_f1_vs_a0', 'delta_auc_vs_a0']].to_string(index=False))
    seconds = result['completion'].get('seconds')
    if seconds is not None:
        print(f'{stage}: stage wall-clock seconds={seconds:.1f}', flush=True)


def development(stages, fast):
    for stage in stages:
        show(stage, t.phase4c_run(stage, fast))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('status', 'smoke', 'run', 'imbalance', 'final', 'ablation',
                                           'holdout', 'verify'))
    parser.add_argument('--smoke', action='store_true', help='With status/verify: inspect the smoke evidence')
    parser.add_argument('--reevaluate-holdout', metavar='REASON',
                        help='Only with "holdout": explicit approval to refit after lost or invalid predictions')
    args = parser.parse_args()
    if args.reevaluate_holdout is not None and args.action != 'holdout':
        parser.error('--reevaluate-holdout is only valid with the holdout action')
    if args.smoke and args.action not in ('status', 'verify'):
        parser.error('--smoke applies to status and verify; use the smoke action to run a smoke experiment')
    started = time.perf_counter()
    if args.action == 'status':
        t.phase4c_status(args.smoke)
    elif args.action == 'smoke':
        development(DEVELOPMENT_STAGES, True)
        show('holdout', t.run_holdout(True))
    elif args.action == 'run':
        development(DEVELOPMENT_STAGES, False)
        print('Development stages are complete. The holdout has not been read. Next: scripts/phase4c.py holdout')
    elif args.action in DEVELOPMENT_STAGES:
        development((args.action,), False)
    elif args.action == 'holdout':
        show('holdout', t.run_holdout(False, args.reevaluate_holdout))
    else:
        for stage in DEVELOPMENT_STAGES:
            t.phase4c_verify(stage, args.smoke)
        t.verify_holdout(args.smoke)
    print(f'ACTION {args.action} finished; total seconds={time.perf_counter() - started:.1f}', flush=True)


if __name__ == '__main__':
    main()
