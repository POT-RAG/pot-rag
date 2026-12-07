"""Causal, bounded recent-frame query construction; no historical KV changes."""
from collections import deque
from dataclasses import asdict, dataclass
import math
import time

import torch
import torch.nn.functional as F

from utils.aot_temporal import temporal_pool


@dataclass(frozen=True)
class QueryConfig:
    mode: str = 'latest'
    window: int = 4
    anchor: str = 'first'
    eps: float = 0.1
    max_iter: int = 100
    keep_ratio: float = 0.3
    scaling: float = 1.0
    sigma_t: float = 1.5
    max_dt: float | None = None
    ot_dtype: str = 'float32'

    def __post_init__(self):
        if self.mode not in {'latest', 'mean_recent', 'aot_temporal'}:
            raise ValueError(f'Unknown query mode: {self.mode}')
        if self.window < 2 or self.anchor != 'first' or self.ot_dtype != 'float32':
            raise ValueError('Require window>=2, first-frame anchors, FP32 OT')
        if not (math.isfinite(self.eps) and self.eps > 0 and self.max_iter > 0
                and 0 <= self.keep_ratio <= 1 and math.isfinite(self.scaling)
                and self.scaling >= 0 and math.isfinite(self.sigma_t) and self.sigma_t > 0
                and (self.max_dt is None or (math.isfinite(self.max_dt) and self.max_dt >= 0))):
            raise ValueError('Invalid OT configuration')


class RecentQuery:
    def __init__(self, config=None):
        self.config = QueryConfig(**dict(config or {}))
        self.frames = deque(maxlen=self.config.window)

    @property
    def needs_tokens(self):
        return self.config.mode != 'latest'

    def clear(self):
        self.frames.clear()

    def append(self, frame_index, tokens):
        if not self.needs_tokens:
            return
        if tokens is None or tokens.ndim != 3:
            raise ValueError('Spatial tokens [B,N,C] are required')
        if self.frames and frame_index != self.frames[-1][0] + 1:
            raise ValueError('Recent latent frames must be contiguous and increasing')
        self.frames.append((int(frame_index), tokens.detach()))

    @torch.no_grad()
    def build(self, latest, projection, current_start):
        started = time.perf_counter()
        info = {'configured_mode': self.config.mode, 'effective_mode': 'latest',
                'window_frames': [index for index, _ in self.frames], 'fallback_reason': None}
        if self.frames and self.frames[-1][0] >= current_start:
            raise ValueError('Query contains a current or future latent frame')
        if self.config.mode == 'latest':
            info['query_seconds'] = time.perf_counter() - started
            return latest, info
        if len(self.frames) < self.config.window:
            info['fallback_reason'] = 'insufficient_recent_frames'
            info['query_seconds'] = time.perf_counter() - started
            return latest, info
        if self.frames[-1][0] != current_start - 1:
            raise ValueError('Recent query window must end immediately before current block')
        try:
            tokens = torch.stack([value for _, value in self.frames], dim=1).float()
            if not torch.isfinite(tokens).all():
                raise FloatingPointError('nonfinite_recent_tokens')
            if self.config.mode == 'mean_recent':
                pooled = tokens.mean(dim=(1, 2))
            else:
                options = asdict(self.config)
                for name in ['mode', 'window', 'anchor', 'ot_dtype']:
                    options.pop(name)
                pooled, info['transport'] = temporal_pool(tokens, **options)
            # Same trained affine projection; no averaging of unit descriptors.
            raw = F.linear(pooled, projection.weight.float(),
                           None if projection.bias is None else projection.bias.float())
            if not torch.isfinite(raw).all() or (raw.norm(dim=-1) < 1e-8).any():
                raise FloatingPointError('invalid_projected_query')
            query = F.normalize(raw, dim=-1).to(latest.dtype)
            info['effective_mode'] = self.config.mode
            info['cosine_to_latest'] = F.cosine_similarity(query.float(), latest.float(), dim=-1).tolist()
        except FloatingPointError as error:
            query = latest
            info['fallback_reason'] = str(error)
        info['query_seconds'] = time.perf_counter() - started
        return query, info


def select_history(evicted_descs, query_desc, k_sel):
    """The original cosine/Top-K arithmetic and CPU-pool indexing, unchanged."""
    q = query_desc.unsqueeze(1)
    q_norm = q / (q.norm(dim=-1, keepdim=True) + 1e-8)
    k_norm = evicted_descs / (evicted_descs.norm(dim=-1, keepdim=True) + 1e-8)
    sims = torch.bmm(k_norm, q_norm.transpose(1, 2)).squeeze(-1)
    return torch.topk(sims, k=k_sel, dim=-1)
