#!/usr/bin/env python3
"""MiLD command line.

    python run.py step1   --dataset syn1 --output results    # VCA + FCLS/CLS (shared init)
    python run.py final   --dataset syn1 --output results    # best config -> prediction.mat
    python run.py predict --model weights/model.pt --input Y.mat --output prediction.mat

``final`` writes ``<output>/<dataset>/prediction.mat`` (``A_hat`` / ``M_hat`` /
``Y_hat``) and ``model.pt`` for later ``predict`` runs.  Dataset paths, the
training hyper-parameters (``best``) and the initialisation mode (``init``) all
live in ``configs/mild.json``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.io as sio

import core
from train import load_single, train

HERE = Path(__file__).resolve().parent
CONFIG_DEFAULT = HERE / 'configs' / 'mild.json'


def dataset_base(source: dict, key: str, data, root: Path) -> dict:
    base = dict(source.get('fixed', {}))
    base.update(source['datasets'][key])
    base['dataset'] = key
    base['init'] = source.get('init', 'fcls')
    base['curriculum'] = source.get('curriculum', {})
    base['root'] = str(root)
    base['data'] = str(core.resolve_data_arg(key, data if data else base.get('data')))
    return base


def ensure_step1(source: dict, key: str, data, root: Path) -> None:
    import data as step1
    base = dataset_base(source, key, data, root)
    summary = Path(root) / key / 'single_phase' / 'single_phase_summary.mat'
    meta = Path(root) / key / 'single_phase' / 'metrics.json'
    if summary.is_file() and meta.is_file():
        rec = json.loads(meta.read_text())
        if (float(rec.get('denoise_sigma', -1)) == float(base['sigma'])
                and str(rec.get('data')) == str(base['data'])):
            print(f'[step1] {key}: reuse {summary}', flush=True)
            return
    step1.run(key, root, float(base['sigma']), trials=int(source.get('vca_trials', 8)),
              data=base['data'])


def mode_final(source: dict, key: str, data, root: Path) -> Path:
    base = dataset_base(source, key, data, root)
    if 'best' not in source or key not in source['best']:
        raise SystemExit(f'config has no explicit parameters for {key!r} in "best"')
    cfg = {**source['best'][key], **{k: base[k] for k in
                                     ('dataset', 'root', 'data', 'sigma', 'init', 'curriculum')}}
    out_dir = core.ensure_dir(Path(root) / key)

    result = train(cfg, verbose=True)
    spec = core.get_spec(key, cfg['data'])
    ds = core.load_dataset(spec, float(cfg['sigma']))
    if not spec.has_truth and ds.m_ref is None:      # no ground truth: VCA phase 1 is the reference
        single = load_single(Path(root), key, cfg.get('guide', 'fcls'))
        ds.m_ref = np.repeat(single['M_vca'][:, :, :1], spec.T, axis=2)
    _, a_aligned, _ = core.align(result['M_hat'], result['A_hat'], ds)

    sio.savemat(out_dir / 'prediction.mat', {
        'A_hat': result['A_hat'].astype(np.float32),
        'A_hat_aligned': a_aligned.astype(np.float32),
        'M_hat': result['M_hat'].astype(np.float32),
        'Y_hat': result['Y_hat'].astype(np.float32)})

    if result.get('net') is not None:
        import torch
        torch.save({'state': result['net'].state_dict(), 'dataset': key,
                    'sigma': float(cfg['sigma']),
                    'zt_source': getattr(result['net'], 'zt_source', 'fcls'),
                    'model_options': {k: cfg[k] for k in ('encoder', 'fusion_mode', 'encoder_width',
                                                          'reduction_factor', 'window', 'fusion_scale',
                                                          'residual_scale', 'use_residual')
                                      if k in cfg},
                    'permutations': result['net'].orders.cpu().tolist()
                    if hasattr(result['net'], 'orders') else None}, out_dir / 'model.pt')
    print(f'[final] {key}: -> {out_dir / "prediction.mat"}', flush=True)
    return out_dir / 'prediction.mat'


def main() -> None:
    p = argparse.ArgumentParser(description='MiLD: initialise, train, predict.')
    p.add_argument('mode', choices=['step1', 'final', 'predict'])
    p.add_argument('--dataset', default=None, choices=core.DATASET_KEYS)
    p.add_argument('--data', default=None, help='dataset .mat (or the real2 patch directory)')
    p.add_argument('--config', type=Path, default=CONFIG_DEFAULT)
    p.add_argument('--output', type=Path, default=Path('results'), help='results root')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--model', type=Path, default=None, help='checkpoint (predict only)')
    p.add_argument('--input', type=Path, default=None, help='observation cube (predict only)')
    args = p.parse_args()

    if args.mode == 'predict':
        from predict import run as predict_run
        if args.model is None or args.input is None or args.output is None:
            raise SystemExit('predict needs --model, --input and --output')
        predict_run(args.model, args.input, args.output)
        return

    if not args.dataset:
        raise SystemExit('--dataset is required for step1/final')
    source = json.loads(Path(args.config).read_text(encoding='utf-8'))
    root = core.ensure_dir(Path(args.output))
    key = args.dataset

    if args.mode == 'step1':
        import data as step1
        base = dataset_base(source, key, args.data, root)
        step1.run(key, root, float(base['sigma']),
                  trials=int(source.get('vca_trials', 8)), data=base['data'])
        return

    import torch
    torch.set_num_threads(args.threads)
    ensure_step1(source, key, args.data, root)
    mode_final(source, key, args.data, root)


if __name__ == '__main__':
    main()
