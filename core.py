#!/usr/bin/env python3
"""MiLD core: dataset specs/loaders, alignment, metrics and plotting.

Five datasets, three different ``.mat`` layouts, one API:

    syn1   synth_dataset_ex1.mat   (L,H,W,T)=(224,50,50,6),   P=3, GT A + M_nt
    syn2   synth_dataset_ex2.mat   (L,H,W,T)=(198,50,50,15),  P=4, GT A + M_nt
    real2  neon3_data7_...mat      (H,W,L,T)=(100,100,150,5), P=4, no GT
    tahoe  tahoe_Y_1.mat           (L,H,W,T)=(173,150,110,6), P=3, no GT

Metric protocol: NRMSE = ||est-truth||_F/||truth||_F pooled over phases.
Endmember order is only identifiable up to a permutation, so every phase is
first matched to the reference (GT spatial-mean endmembers, or the first-phase
VCA set for the two real datasets) with the Hungarian algorithm on spectral
angle and the same permutation is applied to the abundances.  ``NRMSE_E`` uses
the full pixel-wise ``M_nt`` when available (endmember variability),
``NRMSE_E_mean`` the spatial mean.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional

_PKG = Path(__file__).resolve().parent
try:
    _CACHE = _PKG / '.cache'
    _CACHE.mkdir(parents=True, exist_ok=True)
except OSError:                                     # read-only checkout
    _CACHE = Path(tempfile.mkdtemp(prefix='mthu_cache_'))
for _v in ('MPLCONFIGDIR', 'XDG_CACHE_HOME', 'FONTCONFIG_PATH'):
    os.environ.setdefault(_v, str(_CACHE))

import numpy as np
import scipy.io as sio

# ---------------------------------------------------------------------------
# Dataset registry (all paths live here, never inside the training scripts)
# ---------------------------------------------------------------------------
DATA_ROOT = Path(os.environ.get('MTHU_DATA_ROOT', '../data'))
REAL2_DIR = DATA_ROOT / 'dataset0424' / 'neon3' / 'patches' / 'neon3_data7_selected_150'
REAL2_PATCH = 'neon3_data7_selected_150_patch_r100_c200.mat'


@dataclass
class DatasetSpec:
    key: str
    name: str
    data_mat: Path
    P: int
    T: int
    L: int
    H: int
    W: int
    layout: str            # 'LHWT' | 'TLHW' | 'HWLT'
    has_truth: bool
    gt_kind: str = ''      # 'M_nt' | 'M' | ''

    @property
    def N(self) -> int:
        return self.H * self.W


@dataclass
class Dataset:
    spec: DatasetSpec
    y: np.ndarray                      # (T,L,H,W) observed, used for metrics
    y_fit: np.ndarray                  # (T,L,H,W) used for estimation (denoised)
    a_true: Optional[np.ndarray] = None    # (T,P,H,W)
    m_mean: Optional[np.ndarray] = None    # (L,P,T) reference for matching
    m_nt: Optional[np.ndarray] = None      # (L,P,H,W,T) pixel-wise GT endmembers
    m_ref: Optional[np.ndarray] = None     # (L,P,T) reference when there is no GT


SPECS = {
    'syn1': DatasetSpec('syn1', 'syn1 (synth ex1)', DATA_ROOT / 'synth_dataset_ex1.mat',
                        P=3, T=6, L=224, H=50, W=50, layout='LHWT',
                        has_truth=True, gt_kind='M_nt'),
    'syn2': DatasetSpec('syn2', 'syn2 (synth ex2)', DATA_ROOT / 'synth_dataset_ex2.mat',
                        P=4, T=15, L=198, H=50, W=50, layout='LHWT',
                        has_truth=True, gt_kind='M_nt'),
    'real2': DatasetSpec('real2', 'real2 (NEON data7, r100_c200)', REAL2_DIR / REAL2_PATCH,
                         P=4, T=5, L=150, H=100, W=100, layout='HWLT', has_truth=False),
    'tahoe': DatasetSpec('tahoe', 'Tahoe', DATA_ROOT / 'tahoe_Y_1.mat',
                         P=3, T=6, L=173, H=150, W=110, layout='LHWT', has_truth=False),
}
DATASET_KEYS = ['syn1', 'syn2', 'real2', 'tahoe']


def default_data_path(key: str) -> str:
    return str(SPECS[key].data_mat)


def resolve_data_arg(key: str, data: Any) -> Path:
    """Accept a .mat path or the real2 patch directory, return the .mat path."""
    path = Path(data) if data else Path(default_data_path(key))
    if path.is_dir():
        if key != 'real2':
            raise FileNotFoundError(f'{key}: {path} is a directory, expected a .mat file')
        path = path / REAL2_PATCH
    if not path.is_file():
        raise FileNotFoundError(f'{key}: dataset not found: {path}')
    return path


def get_spec(key: str, data: Any = None) -> DatasetSpec:
    if key not in SPECS:
        raise ValueError(f'unknown dataset {key!r}; expected one of {DATASET_KEYS}')
    spec = SPECS[key]
    if data is not None:
        spec = replace(spec, data_mat=resolve_data_arg(key, data))
    return spec


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def ensure_dir(path: Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _to_python(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _to_python(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_python(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(payload: dict, path: Path) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(_to_python(payload), indent=2, ensure_ascii=False), encoding='utf-8')
    return path


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def denoise(y: np.ndarray, sigma: float) -> np.ndarray:
    if sigma is None or sigma <= 0:
        return y
    from scipy.ndimage import gaussian_filter
    return np.stack([gaussian_filter(y[t], sigma=(0, sigma, sigma), mode='nearest')
                     for t in range(y.shape[0])])


def set_seed(seed: int = 42) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def seed_everything(seed: int = 42) -> None:
    set_seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_dataset(spec: DatasetSpec, denoise_sigma: float = 0.0) -> Dataset:
    data = sio.loadmat(str(spec.data_mat))
    a_true = m_mean = m_nt = None

    if spec.layout == 'LHWT':                       # syn1, syn2, tahoe
        key = 'Y' if 'Y' in data else 'HSI_1'
        raw = np.asarray(data[key], dtype=np.float64)                # (L,H,W,T)
        y = np.stack([raw[:, :, :, t] for t in range(spec.T)])
        if spec.gt_kind == 'M_nt':
            m_nt = np.asarray(data['M_nt'], dtype=np.float64)        # (L,P,H,W,T)
            m_mean = np.stack([m_nt[..., t].reshape(spec.L, spec.P, -1).mean(axis=2)
                               for t in range(spec.T)], axis=2)
        if spec.has_truth:
            a = np.asarray(data['A'], dtype=np.float64)              # (P,H,W,T)
            a_true = np.stack([a[:, :, :, t] for t in range(spec.T)])
    elif spec.layout == 'TLHW':                     # syn3
        y = np.asarray(data['Y'], dtype=np.float64)
        a_true = np.asarray(data['A'], dtype=np.float64)
        m_mean = np.transpose(np.asarray(data['M'], dtype=np.float64), (1, 2, 0))
    elif spec.layout == 'HWLT':                     # real2
        raw = np.asarray(data['data'], dtype=np.float64)             # (H,W,L,T)
        y = np.stack([raw[:, :, :, t].transpose(2, 0, 1) for t in range(spec.T)])
    else:
        raise ValueError(spec.layout)

    return Dataset(spec=spec, y=y, y_fit=denoise(y, denoise_sigma), a_true=a_true,
                   m_mean=m_mean, m_nt=m_nt)


# ---------------------------------------------------------------------------
# Single-phase unmixing (VCA + CLS / FCLS)
# ---------------------------------------------------------------------------
def _vca():
    from vca import vca
    return vca


def cls_unmix_phase(y_phase: np.ndarray, endmembers: np.ndarray, spec: DatasetSpec) -> np.ndarray:
    p = spec.P
    ones = np.ones((p, 1))
    e = endmembers
    c = np.linalg.inv(e.T @ e + 1e-12 * np.eye(p))
    a = c @ e.T @ y_phase.reshape(spec.L, -1)
    c1 = c @ ones
    a = a + c1 @ ((1.0 - ones.T @ a) / (ones.T @ c1))
    a = np.clip(a, 0.0, None)
    a = a / (a.sum(axis=0, keepdims=True) + 1e-12)
    return a.reshape(spec.P, spec.H, spec.W)


def cls_unmix(y: np.ndarray, endmembers: np.ndarray, spec: DatasetSpec) -> np.ndarray:
    return np.stack([cls_unmix_phase(y[t], endmembers[:, :, t], spec) for t in range(spec.T)])


def fcls_unmix(y: np.ndarray, endmembers: np.ndarray, spec: DatasetSpec,
               delta: float = 1e-2) -> np.ndarray:
    """Fully constrained least squares: min ||y - Ea||^2 s.t. a>=0, 1'a=1.

    Solved as the standard augmented NNLS problem
        [dE; 1'] a = [dy; 1]
    (the right-hand side of the sum-to-one row is 1, not d).
    """
    from scipy.optimize import nnls
    out = np.empty((spec.T, spec.P, spec.H, spec.W), dtype=np.float64)
    ones = np.ones((1, spec.P))
    for t in range(spec.T):
        e = endmembers[:, :, t]
        augmented = np.vstack([delta * e, ones])
        y2 = y[t].reshape(spec.L, -1)
        target = np.zeros(spec.L + 1)
        abu = np.empty((spec.P, spec.N), dtype=np.float64)
        for i in range(spec.N):
            target[:-1] = delta * y2[:, i]
            target[-1] = 1.0
            abu[:, i] = nnls(augmented, target)[0]
        abu = np.clip(abu, 0.0, None)
        abu = abu / (abu.sum(axis=0, keepdims=True) + 1e-12)
        out[t] = abu.reshape(spec.P, spec.H, spec.W)
    return out


def vca_endmembers(spec: DatasetSpec, y: np.ndarray, seed: int = 0,
                   snr: float = 30.0, trials: int = 8) -> np.ndarray:
    """VCA per phase; ``trials`` random projections, keep the smallest residual."""
    vca = _vca()
    out = np.empty((spec.L, spec.P, spec.T), dtype=np.float64)
    for t in range(spec.T):
        best_res, best_est = None, None
        for trial in range(max(trials, 1)):
            np.random.seed(seed + t * 1000 + trial)
            estimate, _ = vca(y[t].reshape(spec.L, -1), spec.P, snr_input=snr)
            estimate = np.maximum(estimate, 0.0)
            if trials == 1:
                best_est = estimate
                break
            abu = cls_unmix_phase(y[t], estimate, spec)
            residual = np.linalg.norm(y[t].reshape(spec.L, -1) - estimate @ abu.reshape(spec.P, -1))
            if best_res is None or residual < best_res:
                best_res, best_est = residual, estimate
        out[:, :, t] = best_est
    return out


# ---------------------------------------------------------------------------
# Alignment / reconstruction / metrics
# ---------------------------------------------------------------------------
def _hungarian(w: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Match rows of ``w`` (P,L) to rows of ``reference`` (P,L); return order."""
    from scipy.optimize import linear_sum_assignment
    denom = np.outer(np.linalg.norm(w, axis=1), np.linalg.norm(reference, axis=1))
    cost = np.arccos(np.clip((w @ reference.T) / np.maximum(denom, 1e-15), -1, 1))
    rows, cols = linear_sum_assignment(cost)
    order = np.empty(len(reference), dtype=int)
    order[cols] = rows
    return order


def reference_endmembers(ds: Dataset):
    return ds.m_mean if ds.m_mean is not None else ds.m_ref


def align(m_pred: np.ndarray, a_pred: np.ndarray, ds: Dataset):
    ref = reference_endmembers(ds)
    if ref is None:
        return m_pred, a_pred, [list(range(ds.spec.P)) for _ in range(ds.spec.T)]
    perms = [_hungarian(m_pred[:, :, t].T, ref[:, :, t].T) for t in range(ds.spec.T)]
    m_al = np.stack([m_pred[:, perms[t], t] for t in range(ds.spec.T)], axis=2)
    a_al = np.stack([a_pred[t][perms[t]] for t in range(ds.spec.T)], axis=0)
    return m_al, a_al, [list(p) for p in perms]


def reconstruct(endmembers: np.ndarray, abundance: np.ndarray, spec: DatasetSpec) -> np.ndarray:
    out = np.empty((spec.T, spec.L, spec.H, spec.W), dtype=np.float64)
    for t in range(spec.T):
        out[t] = (endmembers[:, :, t] @ abundance[t].reshape(spec.P, -1)).reshape(spec.L, spec.H, spec.W)
    return out


def _ratio(num: float, den: float) -> float:
    return float(np.sqrt(num / max(den, 1e-30)))


def compute_metrics(ds: Dataset, y_pred: np.ndarray, m_pred: np.ndarray,
                    a_pred: np.ndarray) -> dict:
    spec = ds.spec
    m_al, a_al, perms = align(m_pred, a_pred, ds)

    err_y = [float(np.square(y_pred[t] - ds.y[t]).sum()) for t in range(spec.T)]
    base_y = [float(np.square(ds.y[t]).sum()) for t in range(spec.T)]
    metrics = {
        'nrmse_y_global': _ratio(sum(err_y), sum(base_y)),
        'sre_db': float(10 * np.log10(sum(base_y) / max(sum(err_y), 1e-30))),
        'asc_error': float(np.abs(a_al.sum(1) - 1.0).max()),
        'abundance_min': float(a_al.min()),
        'abundance_max': float(a_al.max()),
        'permutations': perms,
    }
    per_time = []
    for t in range(spec.T):
        rec = {'time_index': t + 1,
               'nrmse_y': _ratio(err_y[t], base_y[t]),
               'sre_db': float(10 * np.log10(base_y[t] / max(err_y[t], 1e-30)))}
        if ds.a_true is not None:
            rec['nrmse_a'] = _ratio(float(np.square(a_al[t] - ds.a_true[t]).sum()),
                                    float(np.square(ds.a_true[t]).sum()))
        if ds.m_nt is not None:
            gt = ds.m_nt[..., t]
            est = m_al[:, :, t][:, :, None, None]
            rec['nrmse_e'] = _ratio(float(np.square(est - gt).sum()), float(np.square(gt).sum()))
        ref = reference_endmembers(ds)
        if ref is not None:
            if ds.m_mean is not None:
                rec['nrmse_e_mean'] = _ratio(float(np.square(m_al[:, :, t] - ref[:, :, t]).sum()),
                                             float(np.square(ref[:, :, t]).sum()))
            num = np.sum(m_al[:, :, t] * ref[:, :, t], axis=0)
            den = np.linalg.norm(m_al[:, :, t], axis=0) * np.linalg.norm(ref[:, :, t], axis=0)
            rec['sam_deg'] = float(np.degrees(np.arccos(np.clip(num / (den + 1e-12), -1, 1))).mean())
        per_time.append(rec)
    metrics['per_time'] = per_time

    if ds.a_true is not None:
        num = sum(float(np.square(a_al[t] - ds.a_true[t]).sum()) for t in range(spec.T))
        den = sum(float(np.square(ds.a_true[t]).sum()) for t in range(spec.T))
        metrics['nrmse_a_global'] = _ratio(num, den)
        metrics['rmse_a_global'] = float(np.sqrt(num / (spec.T * spec.P * spec.N)))
    if ds.m_nt is not None:
        num = sum(float(np.square(m_al[:, :, t][:, :, None, None] - ds.m_nt[..., t]).sum())
                  for t in range(spec.T))
        den = sum(float(np.square(ds.m_nt[..., t]).sum()) for t in range(spec.T))
        metrics['nrmse_e_global'] = _ratio(num, den)
    ref = reference_endmembers(ds)
    if ref is not None:
        if ds.m_mean is not None:
            num = sum(float(np.square(m_al[:, :, t] - ref[:, :, t]).sum()) for t in range(spec.T))
            den = sum(float(np.square(ref[:, :, t]).sum()) for t in range(spec.T))
            metrics['nrmse_e_mean_global'] = _ratio(num, den)
        num_s = den_s = 0.0
        for t in range(spec.T):
            a, b = m_al[:, :, t], ref[:, :, t]
            num_s += float(np.sum(a * b, axis=0).sum())
            den_s += float((np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)).sum())
        metrics['sam_deg_global'] = float(np.degrees(np.arccos(np.clip(num_s / (den_s + 1e-12), -1, 1))))
        # mean over phases/endmembers of the per-phase SAM (what the papers usually quote)
        metrics['sam_deg_mean'] = float(np.mean([p['sam_deg'] for p in per_time if 'sam_deg' in p]))
    return metrics


HEADLINE = ['nrmse_a_global', 'nrmse_e_global', 'nrmse_e_mean_global', 'sam_deg_mean',
            'sam_deg_global', 'nrmse_y_global', 'sre_db', 'asc_error', 'rmse_a_global']


def headline(metrics: dict) -> dict:
    return {k: metrics[k] for k in HEADLINE if k in metrics}


def score_of(metrics: dict):
    """Selection score: unmixing products when GT exists, else reconstruction."""
    if 'nrmse_a_global' in metrics:
        e = metrics.get('nrmse_e_global', metrics.get('nrmse_e_mean_global', 0.0))
        return float(metrics['nrmse_a_global'] + e), 'NRMSE_A + NRMSE_E'
    return float(metrics['nrmse_y_global']), 'NRMSE_Y'


def save_metrics_csv(rows: list, path: Path) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    keys = [k for k in HEADLINE if any(k in row for row in rows)]
    with path.open('w', encoding='utf-8') as handle:
        handle.write(','.join(['run'] + keys) + '\n')
        for row in rows:
            handle.write(','.join([str(row.get('run', 'final'))] +
                                  [f'{float(row[k]):.10f}' if row.get(k) is not None else ''
                                   for k in keys]) + '\n')
    return path


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def plot_abundance_comparison(rows, spec: DatasetSpec, path_prefix: Path, dpi: int = 160) -> list:
    """rows: [(label, (T,P,H,W))] -> one figure per endmember (rows x phases)."""
    plt = _plt()
    paths = []
    for k in range(spec.P):
        cubes = [cube[:, k] for _, cube in rows]
        labels = [label for label, _ in rows]
        fig, axes = plt.subplots(len(cubes), spec.T, figsize=(1.6 * spec.T, 1.9 * len(cubes)),
                                 gridspec_kw={'left': 0.07, 'right': 0.92, 'bottom': 0.02,
                                              'top': 0.9, 'wspace': 0.04, 'hspace': 0.08})
        axes = np.atleast_2d(axes)
        image = None
        for r, cube in enumerate(cubes):
            for t in range(spec.T):
                ax = axes[r, t]
                image = ax.imshow(cube[t], cmap='jet', vmin=0.0, vmax=1.0,
                                  interpolation='nearest', aspect='auto')
                ax.set_xticks([]); ax.set_yticks([])
                if r == 0:
                    ax.set_title(f't={t + 1}', fontsize=8)
                if t == 0:
                    ax.set_ylabel(labels[r], fontsize=9)
        fig.suptitle(f'Abundance comparison - endmember {k + 1}', fontsize=11, y=0.98)
        cax = fig.add_axes([0.935, 0.1, 0.012, 0.76])
        cbar = fig.colorbar(image, cax=cax)
        cbar.set_label('Abundance', fontsize=8)
        cbar.ax.tick_params(labelsize=7)
        out = Path(path_prefix).parent / f'{Path(path_prefix).name}_endmember{k + 1}.png'
        ensure_dir(out.parent)
        fig.savefig(out, dpi=dpi, bbox_inches='tight', pad_inches=0.01, facecolor='white')
        plt.close(fig)
        paths.append(out)
    return paths


def plot_endmembers(rows, spec: DatasetSpec, path: Path, dpi: int = 180) -> Path:
    """rows: [(label, (L,P,T))] -> one panel per endmember, one curve per phase."""
    plt = _plt()
    fig = plt.figure(figsize=(3.4 * spec.P, 1.7 * len(rows)), facecolor='white')
    gap, margin = 0.055, 0.05
    width = (1 - 2 * margin - (spec.P - 1) * gap) / spec.P
    height = (1 - 2 * margin - (len(rows) - 1) * gap) / len(rows)
    cmap = plt.get_cmap('viridis', spec.T)
    for r, (label, cube) in enumerate(rows):
        for k in range(spec.P):
            ax = fig.add_axes([margin + k * (width + gap),
                               1 - margin - (r + 1) * height - r * gap, width, height])
            for t in range(spec.T):
                ax.plot(np.arange(1, spec.L + 1), cube[:, k, t], linewidth=0.9,
                        color=cmap(t), label=f't={t + 1}')
            if k == 0:
                ax.set_ylabel(label, fontsize=10)
            if r == len(rows) - 1:
                ax.set_xlabel(f'EM #{k + 1}', fontsize=9)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.25)
            if r == 0 and k == 0 and spec.T <= 6:
                ax.legend(fontsize=6, loc='best', ncol=2)
    ensure_dir(Path(path).parent)
    fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return Path(path)


def plot_curves(series: dict, path: Path, title: str, ylabel: str = 'loss', log: bool = True) -> Path:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for label, values in series.items():
        if not values:
            continue
        ax.plot(np.arange(1, len(values) + 1), values, linewidth=1.4, label=label)
    if log:
        ax.set_yscale('log')
    ax.set_xlabel('epoch / repeat'); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.grid(alpha=0.28); ax.legend(fontsize=8)
    fig.tight_layout()
    ensure_dir(Path(path).parent)
    fig.savefig(path, dpi=170, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return Path(path)


# ---------------------------------------------------------------------------
# Abundance RGB composite (syn1-style, T=6 / P=3)
# ---------------------------------------------------------------------------
def plot_rgb(rows, out: Path, dpi: int = 300) -> Path:
    """rows: [(label, (T,P,H,W))]; one column per phase, RGB = the three endmembers."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({'font.family': 'sans-serif',
                         'font.sans-serif': ['Arial', 'DejaVu Sans', 'Liberation Sans'],
                         'svg.fonttype': 'none'})
    out = Path(out)
    fig, axes = plt.subplots(len(rows), 6, figsize=(10.2, 1.85 * len(rows) + 0.9))
    fig.subplots_adjust(left=0.155, right=0.99, bottom=0.10, top=0.97,
                        wspace=0.055, hspace=0.065)
    for r, (label, abundance) in enumerate(rows):
        rgb = np.clip(np.moveaxis(np.asarray(abundance, np.float64), 1, -1), 0.0, 1.0)
        for phase in range(6):
            ax = axes[r, phase]
            ax.imshow(rgb[phase], origin='upper', interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color('#3a3a3a'); sp.set_linewidth(0.45)
            if r == 0:
                ax.set_title(f'Time {phase + 1}', fontsize=11, pad=6)
            if phase == 0:
                ax.set_ylabel(label, fontsize=8, labelpad=6)
    colors = ['#e00000', '#00aa00', '#0000e0']
    fig.legend(handles=[Patch(facecolor=c, label=f'Endmember {i}')
                        for i, c in enumerate(colors, start=1)],
               loc='lower center', bbox_to_anchor=(0.55, 0.012), ncols=3,
               frameon=False, fontsize=9)
    out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'svg'):
        fig.savefig(out.with_suffix('.' + suffix), dpi=dpi, facecolor='white')
    plt.close(fig)
    return out.with_suffix('.png')
