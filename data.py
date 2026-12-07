#!/usr/bin/env python3
"""Step 1 (shared initialisation): per-phase VCA + FCLS/CLS for every dataset.

Output: ``<root>/<dataset>/single_phase/`` with one .mat per phase, the summary
(VCA endmembers, FCLS/CLS abundances, permutations), the single-phase metrics
and figures.  This stage is deterministic (fixed VCA seeds) and is shared by the
two methods, so both start from the same initialisation.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy.io as sio

import core

HERE = Path(__file__).resolve().parent
VCA_TRIALS = 8


def run(dataset: str, out_root: Path, sigma: float | None = None, trials: int = VCA_TRIALS,
        data=None, verbose: bool = True) -> dict:
    spec = core.get_spec(dataset, data)
    if sigma is None:
        raise ValueError('sigma must be given explicitly (it lives in the dataset config)')
    ds = core.load_dataset(spec, float(sigma))
    y = ds.y_fit
    out_dir = core.ensure_dir(Path(out_root) / dataset / 'single_phase')
    fig_dir = core.ensure_dir(out_dir / 'figures')

    if verbose:
        print(f'[step1] {spec.name}: L={spec.L} P={spec.P} H={spec.H} W={spec.W} T={spec.T} '
              f'sigma={sigma} data={spec.data_mat}', flush=True)

    m_vca = core.vca_endmembers(spec, y, seed=0, trials=int(trials))
    if not spec.has_truth and ds.m_ref is None:
        # no ground truth: the first phase VCA set is the common reference
        ds.m_ref = np.repeat(m_vca[:, :, :1], spec.T, axis=2)
    a_fcls = core.fcls_unmix(y, m_vca, spec)
    a_cls = core.cls_unmix(y, m_vca, spec)

    for t in range(spec.T):
        sio.savemat(out_dir / f'phase{t + 1}.mat',
                    {'M_vca': m_vca[:, :, t], 'abu_est': a_fcls[t], 'abu_est_cls': a_cls[t]})

    met_fcls = core.compute_metrics(ds, core.reconstruct(m_vca, a_fcls, spec), m_vca, a_fcls)
    met_cls = core.compute_metrics(ds, core.reconstruct(m_vca, a_cls, spec), m_vca, a_cls)
    m_al, a_fcls_al, perms = core.align(m_vca, a_fcls, ds)
    _, a_cls_al, _ = core.align(m_vca, a_cls, ds)

    payload = {'M_vca': m_vca.astype(np.float32), 'A_fcls': a_fcls.astype(np.float32),
               'A_cls': a_cls.astype(np.float32),
               'A_fcls_aligned': a_fcls_al.astype(np.float32),
               'A_cls_aligned': a_cls_al.astype(np.float32),
               'M_vca_aligned': m_al.astype(np.float32),
               'permutations': np.asarray(perms)}
    if ds.a_true is not None:
        payload['A_true'] = ds.a_true.astype(np.float32)
    if ds.m_mean is not None:
        payload['M_mean'] = ds.m_mean.astype(np.float32)
    sio.savemat(out_dir / 'single_phase_summary.mat', payload)

    core.save_json({'stage': 'single_phase (VCA + FCLS/CLS)', 'dataset': spec.name,
                    'data': str(spec.data_mat), 'denoise_sigma': float(sigma),
                    'vca_trials': int(trials),
                    'metrics_fcls': met_fcls, 'metrics_cls': met_cls},
                   out_dir / 'metrics.json')
    core.save_metrics_csv([{'run': 'fcls', **met_fcls}, {'run': 'cls', **met_cls}],
                          out_dir / 'metrics.csv')

    if ds.a_true is not None:
        core.plot_abundance_comparison([('Ground truth', ds.a_true), ('VCA + FCLS', a_fcls_al)],
                                       spec, fig_dir / 'abundance_single_phase')
        core.plot_endmembers([('Ground truth', ds.m_mean), ('VCA', m_vca)],
                             spec, fig_dir / 'endmembers_single_phase.png')
    else:
        core.plot_abundance_comparison([('VCA + FCLS', a_fcls_al), ('VCA + CLS', a_cls_al)],
                                       spec, fig_dir / 'abundance_single_phase')
        core.plot_endmembers([('Reference (VCA t1)', ds.m_ref), ('VCA (estimated)', m_vca)],
                             spec, fig_dir / 'endmembers_single_phase.png')

    if verbose:
        for tag, met in (('FCLS', met_fcls), ('CLS', met_cls)):
            print(f'[step1] {tag}: ' +
                  '  '.join(f'{k}={v:.5f}' for k, v in core.headline(met).items()), flush=True)
    return {'metrics_fcls': met_fcls, 'metrics_cls': met_cls}
