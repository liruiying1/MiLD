#!/usr/bin/env python3
"""MiLD multi-temporal unmixing network, generalised to any (L,P,H,W,T).
hyper-parameter (see ``configs/mild.json``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core import Dataset, DatasetSpec, seed_everything

EPS = 1e-8


def asc_normalize(x: torch.Tensor, dim: int = 0, eps: float = EPS) -> torch.Tensor:
    x = x.clamp(min=eps)
    return x / x.sum(dim=dim, keepdim=True)


# ---------------------------------------------------------------------------
# Temporal fusion blocks
# ---------------------------------------------------------------------------
class BoundedTemporalCNN(nn.Module):
    """Residual temporal MLP with a tanh bound (local variant)."""

    def __init__(self, feature_dim: int, reduction_factor: int = 4, dropout_rate: float = 0.1,
                 residual_scale: float = 0.1):
        super().__init__()
        hidden_dim = max(feature_dim // reduction_factor, 1)
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, feature_dim),
        )
        self.residual_scale = residual_scale
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x):
        return asc_normalize(x + self.residual_scale * torch.tanh(self.mlp(x)), dim=0)


class BoundedTemporalFusion(nn.Module):
    """Learned softmax weighting over the circular window (local variant)."""

    def __init__(self, feature_dim: int, n_timesteps: int = 5, reduction_factor: int = 4,
                 residual_scale: float = 0.1):
        super().__init__()
        self.n_timesteps = n_timesteps
        self.centre_index = n_timesteps // 2
        self.cnn_module = BoundedTemporalCNN(feature_dim, reduction_factor,
                                             residual_scale=residual_scale)
        hidden = max(feature_dim // reduction_factor, 1)
        self.weight_learner = nn.Sequential(
            nn.Linear(feature_dim, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 1),
        )
        init_bias = torch.zeros(n_timesteps)
        init_bias[self.centre_index] = 4.0
        self.phase_bias = nn.Parameter(init_bias)

    def forward(self, features):
        processed = [feat if i == self.centre_index else self.cnn_module(feat)
                     for i, feat in enumerate(features)]
        stacked = torch.stack(processed, dim=1)                     # (P, n_win, HW)
        logits = self.weight_learner(stacked).squeeze(-1) + self.phase_bias
        weights = F.softmax(logits, dim=1)
        fused = torch.sum(stacked * weights.unsqueeze(-1), dim=1)
        return asc_normalize(fused, dim=0)


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
class AttnTrunk(nn.Module):
    """Global attention over 5x5 patches: 10x10 = 100 tokens, 4 heads, 2 layers."""

    def __init__(self, L: int, P: int, width: int = 128, patch: int = 5, heads: int = 4,
                 depth: int = 2):
        super().__init__()
        self.patch = nn.Conv2d(L, width, patch, stride=patch)
        n_tok = (50 // patch) ** 2
        self.pos = nn.Parameter(torch.zeros(1, n_tok, width))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=width, nhead=heads, dim_feedforward=2 * width,
                                       dropout=0.0, batch_first=True, activation='gelu')
            for _ in range(depth)])
        self.head = nn.Conv2d(width, P, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        z = self.patch(x)
        b, c, h, w = z.shape
        t = z.flatten(2).transpose(1, 2) + self.pos
        for blk in self.blocks:
            t = blk(t)
        z = t.transpose(1, 2).reshape(b, c, h, w)
        z = nn.functional.interpolate(z, size=x.shape[-2:], mode='bilinear', align_corners=False)
        return self.head(z)


class SpatialTrunk(nn.Module):
    """1x1 (baseline) or dilated 3x3 stack: the only backbone change."""

    def __init__(self, L: int, P: int, width: int = 128, kind: str = 'pointwise'):
        super().__init__()
        if kind == 'pointwise':
            self.net = nn.Sequential(
                nn.Conv2d(L, width, 1), nn.ReLU(),
                nn.Conv2d(width, width // 2, 1), nn.ReLU(),
                nn.Conv2d(width // 2, P, 1),
            )
        elif kind == 'attn':
            self.net = AttnTrunk(L, P, width)
        elif kind == 'dilated':
            self.net = nn.Sequential(
                nn.Conv2d(L, width, 3, padding=1, dilation=1), nn.ReLU(),
                nn.Conv2d(width, width, 3, padding=2, dilation=2), nn.ReLU(),
                nn.Conv2d(width, width // 2, 3, padding=4, dilation=4), nn.ReLU(),
                nn.Conv2d(width // 2, P, 3, padding=1),
            )
        else:
            raise ValueError(kind)
        if kind != 'attn':          # AttnTrunk zero-inits its own head
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


class MiLDNet(nn.Module):
    def __init__(self, spec: DatasetSpec, encoder: str = 'conv', fusion_mode: str = 'server',
                 encoder_width: int = 128, reduction_factor: int = 16, window: int = 5,
                 base: Optional[torch.Tensor] = None, residual_scale: float = 0.25,
                 fusion_scale: float = 0.1,
                 zt_source=None, branches=None, permutations=None,
                 use_residual=True):
        super().__init__()
        self.spec = spec
        self.P, self.T, self.L, self.H, self.W = spec.P, spec.T, spec.L, spec.H, spec.W
        self.N = spec.H * spec.W
        self.window = int(window)
        self.half = self.window // 2
        self.encoder_kind = encoder
        self.fusion_mode = fusion_mode
        self.residual_scale = residual_scale

        self.zt_source = zt_source or ('fcls' if encoder == 'residual' else 'conv')
        self.use_residual = bool(use_residual)
        if self.zt_source == 'single':
            self.trunk = SpatialTrunk(spec.L,spec.P,encoder_width,'attn') if self.use_residual else nn.Identity()
        elif encoder == 'residual':
            assert base is not None, 'the residual encoder needs the single-phase base'
            self.register_buffer('base', base)
            self.trunk = nn.Sequential(
                nn.Conv2d(spec.L, encoder_width, 1), nn.ReLU(),
                nn.Conv2d(encoder_width, encoder_width // 2, 1), nn.ReLU(),
                nn.Conv2d(encoder_width // 2, spec.P, 1),
            )
            nn.init.zeros_(self.trunk[-1].weight)
            nn.init.zeros_(self.trunk[-1].bias)
        else:
            w = encoder_width
            self.trunk = nn.Sequential(
                nn.Conv2d(spec.L, w, 1), nn.BatchNorm2d(w, momentum=0.9), nn.Dropout(0.1), nn.ReLU(),
                nn.Conv2d(w, w // 2, 1), nn.BatchNorm2d(w // 2, momentum=0.9), nn.ReLU(),
                nn.Conv2d(w // 2, spec.P, 1), nn.BatchNorm2d(spec.P, momentum=0.9),
            )
            self.trunk.apply(weights_init)
        self.last_residual: Optional[torch.Tensor] = None

        if fusion_mode == 'server':
            self.fusions = nn.ModuleList([
                TemporalFeatureFusion(self.N, self.window, reduction_factor) for _ in range(spec.T)
            ])
        elif fusion_mode == 'bounded':
            self.fusions = nn.ModuleList([
                BoundedTemporalFusion(self.N, self.window, reduction_factor,
                                      residual_scale=fusion_scale) for _ in range(spec.T)
            ])
        else:
            raise ValueError(f'unknown fusion_mode {fusion_mode!r}')

        self.decoders = nn.ModuleList([
            nn.Sequential(nn.Conv2d(spec.P, spec.L, kernel_size=1, bias=False), nn.ReLU())
            for _ in range(spec.T)
        ])

        if self.zt_source == 'single':
            self.branches = nn.ModuleList(branches)
            self.register_buffer('orders',torch.as_tensor(permutations,dtype=torch.long))

    def single(self, y):
        maps = []
        for t, branch in enumerate(self.branches):
            x = y[t].reshape(self.L,-1).T
            a = branch.encode(x[:,None].expand(-1,4,-1)).mean(1).T
            maps.append(a.reshape(self.P,self.H,self.W)[self.orders[t]])
        return torch.stack(maps)

    # -- helpers ---------------------------------------------------------
    @torch.no_grad()
    def init_decoders(self, endmembers: np.ndarray) -> None:
        for t in range(self.T):
            w = torch.as_tensor(endmembers[:, :, t])[:, :, None, None]
            self.decoders[t][0].weight.copy_(w)

    @torch.no_grad()
    def clamp_decoders(self, low: float = 1e-6, high: float = 1.0) -> None:
        for decoder in self.decoders:
            decoder[0].weight.data.clamp_(low, high)

    def endmember_tensor(self) -> torch.Tensor:
        """(L,P,T)"""
        return torch.stack([d[0].weight.squeeze(3).squeeze(2) for d in self.decoders], dim=2)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if self.zt_source == 'single':
            z = self.single(x)
            if not self.use_residual:
                return z
            self.last_residual = self.residual_scale*torch.tanh(self.trunk(x))
            a = (z+self.last_residual).clamp_min(0)
            mass = a.sum(1,keepdim=True)
            return torch.where(mass>0,a/mass.clamp_min(1e-12),z)
        if self.encoder_kind == 'residual':
            residual = self.residual_scale * torch.tanh(self.trunk(x))
            self.last_residual = residual
            abu = torch.clamp(self.base + residual, min=0.0)
            return abu / (abu.sum(dim=1, keepdim=True) + EPS)
        self.last_residual = None
        return torch.softmax(self.trunk(x), dim=1)

    # -- forward ---------------------------------------------------------
    def forward(self, x: torch.Tensor):
        abu0 = self.encode(x)                                        # (T,P,H,W)
        flat = [abu0[t].reshape(self.P, self.N) for t in range(self.T)]
        fused = []
        for k in range(self.T):
            win = [flat[(k + off) % self.T] for off in range(-self.half, self.half + 1)]
            fused.append(self.fusions[k](win).reshape(self.P, self.H, self.W))
        abu = torch.stack(fused)                                     # (T,P,H,W)
        re_out = torch.stack([self.decoders[t](abu[t]) for t in range(self.T)])
        return re_out, abu


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
@dataclass
class MildConfig:
    encoder: str = 'conv'
    fusion_mode: str = 'server'
    encoder_width: int = 128
    reduction_factor: int = 16
    window: int = 5
    fusion_scale: float = 0.1
    epochs: int = 400
    lr: float = 1e-3
    weight_decay: float = 1e-4
    lr_gamma: float = 0.98
    w_re: float = 1.0
    w_sad: float = 1.0
    w_end: float = 5.0
    w_abu: float = 100.0
    w_sto: float = 0.05
    w_spk: float = 0.0
    end_mode: str = 'vca'          # 'vca' (anchor to VCA) or 'mean' (server train_syn1)
    residual_weight: float = 0.0
    guide: str = 'fcls'
    seed: int = 8
    log_every: int = 100


def _sad_mean(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pred_f = pred.permute(0, 2, 3, 1).reshape(-1, pred.shape[1])
    target_f = target.permute(0, 2, 3, 1).reshape(-1, target.shape[1])
    dot = (pred_f * target_f).sum(dim=-1)
    den = pred_f.norm(dim=-1).clamp(min=eps) * target_f.norm(dim=-1).clamp(min=eps)
    return torch.acos((dot / den).clamp(-1 + 1e-6, 1 - 1e-6)).mean()


def _nuclear(spatial: torch.Tensor, decay: float = 0.5) -> torch.Tensor:
    band, h, w = spatial.shape
    return decay * torch.norm(spatial.reshape(band, h * w), p='nuc')


def build_mild_config(cfg: dict) -> MildConfig:
    keys = set(MildConfig.__dataclass_fields__)
    return MildConfig(**{k: v for k, v in cfg.items() if k in keys})


def _device() -> torch.device:
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def train_mild(ds: Dataset, single: dict, cfg: MildConfig, verbose: bool = True) -> dict:
    spec = ds.spec
    seed_everything(cfg.seed)
    device = _device()

    y = torch.from_numpy(np.ascontiguousarray(ds.y_fit)).float().to(device)
    m_vca = torch.from_numpy(single['M_vca']).float().to(device)
    a_guide = torch.from_numpy(single['A_guide']).float().to(device)

    base = a_guide if cfg.encoder == 'residual' else None
    net = MiLDNet(spec, encoder=cfg.encoder, fusion_mode=cfg.fusion_mode,
                  encoder_width=cfg.encoder_width, reduction_factor=cfg.reduction_factor,
                  window=cfg.window, base=base, fusion_scale=cfg.fusion_scale).to(device)
    net.init_decoders(single['M_vca'])

    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
                                 betas=(0.9, 0.999), eps=1e-8)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=cfg.lr_gamma)

    hist = {k: [] for k in ('total', 're', 'sad', 'end', 'abu', 'sto', 'spk', 'residual')}
    t0 = time.time()
    for epoch in range(cfg.epochs):
        net.train()
        re_out, abu = net(y)

        re_loss = torch.sqrt(sum(F.mse_loss(re_out[t], y[t]) for t in range(spec.T)) / spec.T)
        loss_sad = _sad_mean(re_out, y)
        if cfg.end_mode == 'vca':
            end_loss = sum(F.mse_loss(net.decoders[t][0].weight.squeeze(3).squeeze(2),
                                      m_vca[:, :, t]) for t in range(spec.T)) / spec.T
        else:   # the original end_loss: every endmember towards the mean spectrum
            mean_spectrum = y.mean(dim=(2, 3)).mean(dim=0)
            end_loss = sum(((net.decoders[t][0].weight.squeeze(3).squeeze(2)
                             - mean_spectrum.unsqueeze(1)) ** 2).mean() for t in range(spec.T)) / spec.T
        loss_abu = F.mse_loss(abu, a_guide)
        loss_sto = sum((abu[t].sum(dim=0) - 1.0).pow(2).mean() for t in range(spec.T)) / spec.T
        loss_spk = _nuclear(abu.flatten(0, 1)) if cfg.w_spk else y.new_zeros(())
        loss_res = (net.last_residual.pow(2).mean()
                    if net.last_residual is not None else y.new_zeros(()))

        total = (cfg.w_re * re_loss + cfg.w_sad * loss_sad + cfg.w_end * end_loss
                 + cfg.w_abu * loss_abu + cfg.w_sto * loss_sto + cfg.w_spk * loss_spk
                 + cfg.residual_weight * loss_res)
        optimizer.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        optimizer.step()
        net.clamp_decoders()
        scheduler.step()

        for key, value in (('total', total), ('re', re_loss), ('sad', loss_sad), ('end', end_loss),
                           ('abu', loss_abu), ('sto', loss_sto), ('spk', loss_spk),
                           ('residual', loss_res)):
            hist[key].append(float(value.item()))

        if verbose and ((epoch + 1) % cfg.log_every == 0 or epoch == 0):
            print(f'[mild][{epoch + 1:04d}/{cfg.epochs}] total={total.item():.5f} '
                  f're={re_loss.item():.5f} sad={loss_sad.item():.5f} end={end_loss.item():.5f} '
                  f'abu={loss_abu.item():.6f} spk={loss_spk.item():.5f} '
                  f'res={loss_res.item():.6f} lr={scheduler.get_last_lr()[0]:.2e}', flush=True)

    net.eval()
    with torch.no_grad():
        re_out, abu = net(y)
    elapsed = time.time() - t0

    return {'A_hat': abu.detach().cpu().numpy(),
            'M_hat': net.endmember_tensor().detach().cpu().numpy(),
            'Y_hat': re_out.detach().cpu().numpy(),
            'history': hist, 'elapsed': elapsed, 'net': net,
            'n_params': sum(p.numel() for p in net.parameters()),
            'device': str(device)}


# ---------------------------------------------------------------------------
# Backbone blocks (inlined from the original model_syn1.py)
# ---------------------------------------------------------------------------
def weights_init(m):
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight.data)


def _asc_normalize(x, dim=0, eps=1e-8):
    x = x.clamp(min=eps)
    return x / x.sum(dim=dim, keepdim=True)


class TemporalCNN(nn.Module):
    """Per-phase residual MLP with LayerNorm + ASC normalisation (original block)."""

    def __init__(self, feature_dim, reduction_factor=4, dropout_rate=0.1):
        super().__init__()
        hidden = max(feature_dim // reduction_factor, 1)
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate), nn.Linear(hidden, feature_dim))
        self.norm = nn.LayerNorm(feature_dim)

    def forward(self, x):
        return _asc_normalize(self.norm(x + self.mlp(x)), dim=0)


class TemporalFeatureFusion(nn.Module):
    """Circular-window temporal fusion; the centre phase passes through untouched."""

    def __init__(self, feature_dim, n_timesteps=5, reduction_factor=4):
        super().__init__()
        self.feature_dim = feature_dim
        self.n_timesteps = n_timesteps
        self.cnn_module = TemporalCNN(feature_dim, reduction_factor)
        hidden = max(feature_dim // reduction_factor, 1)
        self.weight_learner = nn.Sequential(nn.Linear(feature_dim, hidden),
                                            nn.ReLU(inplace=True), nn.Linear(hidden, 1))

    def forward(self, features):
        processed = []
        for i, feat in enumerate(features):
            processed.append(feat if i == self.n_timesteps // 2 else self.cnn_module(feat))
        stacked = torch.stack(processed, dim=1)
        weights = F.softmax(self.weight_learner(stacked).squeeze(-1), dim=1).unsqueeze(-1)
        return _asc_normalize(torch.sum(stacked * weights, dim=1), dim=0)


# ---------------------------------------------------------------------------
# Optional per-phase single-date encoder (init="single")
# ---------------------------------------------------------------------------
def acos(z):
    return z.clamp(-1 + 1e-7, 1 - 1e-7).acos()


class SingleEncoder(nn.Module):
    """Per-phase spectral encoder; four heads vote on the abundance vector."""

    def __init__(self, bands, materials):
        super().__init__()
        self.decoder = nn.Linear(materials, bands, bias=False)
        self.encoder = nn.Sequential(nn.Linear(4 * bands, bands, bias=False),
                                     nn.LeakyReLU(.2), nn.Dropout(.5), nn.BatchNorm1d(bands))
        self.heads = nn.ModuleList(nn.Sequential(
            nn.Linear(bands, materials, bias=False), nn.LeakyReLU(.2),
            nn.BatchNorm1d(materials), nn.Dropout(.1)) for _ in range(4))
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, mean=.01, std=.1)
            if isinstance(layer, nn.BatchNorm1d):
                layer.eps, layer.momentum = .001, .01

    def encode(self, x):
        z = x.flatten(1)
        if self.training:
            z = z + .05 * torch.randn_like(z)
        z = self.encoder(z)
        return torch.stack([(3 * head(z)).softmax(-1) for head in self.heads], 1)

    @torch.no_grad()
    def constrain(self):
        self.decoder.weight.clamp_(min=0)

    def endmembers(self):
        return self.decoder.weight
