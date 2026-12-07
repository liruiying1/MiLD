#!/usr/bin/env python3
"""Predict abundances from a trained checkpoint and one observation cube (Y only)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat, savemat

import core
from model import MiLDNet, SingleEncoder


def run(model_path: Path, data_path: Path, out_path: Path) -> None:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    pack = torch.load(model_path, map_location='cpu')
    spec = core.get_spec(pack['dataset'])
    if Path(data_path).suffix.lower() == '.npy':
        obs = np.load(data_path, allow_pickle=False)
    else:
        obs = loadmat(data_path, variable_names=['Y'])['Y'].transpose(3, 0, 1, 2)
    expected = (spec.T, spec.L, spec.H, spec.W)
    if obs.shape != expected or not np.isfinite(obs).all():
        raise ValueError(f'expected a finite observation cube {expected}, got {obs.shape}')
    sigma = float(pack.get('sigma', 0.0))
    obs_fit = core.denoise(obs, sigma) if sigma else obs
    options = dict(pack.get('model_options', {}))
    zt = pack.get('zt_source', 'single')
    branches = [SingleEncoder(spec.L, spec.P) for _ in range(spec.T)] if zt == 'single' else None
    base = None
    if options.get('encoder') == 'residual':
        endmembers = core.vca_endmembers(spec, obs_fit, seed=0, trials=8)
        abundance = core.fcls_unmix(obs_fit, endmembers, spec)
        base = torch.from_numpy(abundance).float()
    model = MiLDNet(spec, base=base, zt_source=zt, branches=branches,
                    permutations=pack.get('permutations'), **options).to(device)
    model.load_state_dict(pack['state'])
    model.eval()
    y = torch.as_tensor(np.ascontiguousarray(obs_fit), dtype=torch.float32, device=device)
    with torch.no_grad():
        recon, abu = model(y)
        endmembers = model.endmember_tensor()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    savemat(out_path, {'A_hat': abu.cpu().numpy(), 'M_hat': endmembers.cpu().numpy(),
                       'Y_hat': recon.cpu().numpy()})
    print(f'[predict] {out_path}  A_hat{tuple(abu.shape)}')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    run(a.model, a.input, a.output)
