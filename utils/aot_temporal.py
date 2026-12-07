#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.



"""AOT temporal OT, extracted from the local AOT implementation.

See aot_source.json for provenance. Only temporal-loop parameters are exposed;
the transport/masking/update formulas are retained. No LLaVA dependencies.
"""
import math
import torch
import torch.nn.functional as F


class AOTCore:
    def Sinkhorn_v1(self, K, u, v, max_iter):
            r = torch.ones_like(u)
            c = torch.ones_like(v)
            thresh = 1e-2
            for i in range(max_iter):
                r0 = r
                r = u / torch.matmul(K, c.unsqueeze(-1)).squeeze(-1)
                c = v / torch.matmul(K.permute(0, 2, 1).contiguous(), r.unsqueeze(-1)).squeeze(-1)
                err = (r - r0).abs().mean()
                if err.item() < thresh:
                    break

            T = torch.matmul(r.unsqueeze(-1), c.unsqueeze(-2)) * K

            return T

    def ota_merge_N_to_M_time(self,
                            anchors,          # (B, M, D)  初始/当前 anchor tokens
                            sources,          # (B, N, D)  待聚合的源 tokens
                            anchors_ts,       # (B,M) 或 (M,)
                            sources_ts,       # (B,N) 或 (N,)
                            eps=0.1,          # Sinkhorn ε
                            max_iter=100,      # Sinkhorn 迭代
                            keep_ratio=0.5,       # 对行概率 p(n|m) 的阈值
                            sigma_t=1.5,      # 时间高斯σ（单位=帧）
                            max_dt=None,      # 超过该时间差直接屏蔽（None 关闭）
                            scaling=1.0,      # 融合步长系数
                            alpha=5.0,        # 语义项权重
                            gamma_t=0.5,      # 时间项权重
                            return_plan=False # 是否返回 Tplan
                            ):
            """
            将 sources (B,N,D) 通过 OTA 软权重聚合到 anchors (B,M,D)：
            - 计算 Tplan (B,N,M)，行归一得 p_row；
            - 对每个源 token：若 max_n p_row < thresh 则保留 (keep)；否则按整行 p_row 软分摊到所有 anchors；
            - 用 (anchor + scaling*agg) / (1 + scaling*load) 更新 anchors。
            返回:
            new_anchors: (B,M,D)
            keep_mask:   (B,N)  True=保留(低于阈值)，False=已参与聚合
            [可选] Tplan: (B,N,M)
            """
            device = anchors.device
            B, M, D = anchors.shape
            assert sources.shape[0] == B and sources.shape[2] == D, "batch 或维度不匹配"

            # === 1) 语义代价：1 - cos ===
            X = sources
            Y = anchors
            Xn = F.normalize(X, dim=-1)                              # (B,N,D)
            Yn = F.normalize(Y, dim=-1)                              # (B,M,D)
            cos = torch.bmm(Xn, Yn.transpose(1, 2)).clamp(-1+1e-6, 1-1e-6)  # (B,N,M)
            C_sim = 1.0 - cos                                            # (B,N,M)
            # # 数值稳：每个 batch 平移到最小为 0
            C_sim = C_sim - C_sim.amin(dim=(1,2), keepdim=True)

            # C = 1.0 - F.cosine_similarity(
            #     sources.unsqueeze(2), 
            #     anchors.unsqueeze(1), dim=3)

            dt = (sources_ts.unsqueeze(-1) - anchors_ts.unsqueeze(1)).abs()  # (B,N,M)
            C_time = 1.0 - torch.exp(-(dt*dt) / (2.0*(sigma_t**2) + 1e-9))   # ∈[0,1)
            if max_dt is not None:
                C_time = C_time + (dt > float(max_dt)).to(C_time.dtype) * 1e6

            C = C_sim * C_time


            # === 2) Sinkhorn 得运输计划 Tplan ===
            K = torch.exp(-C / eps)                                  # (B,N,M)
            mu = torch.full((B, X.shape[1]), 1.0 / X.shape[1], device=device, dtype=K.dtype)
            nu = torch.full((B, Y.shape[1]), 1.0 / Y.shape[1], device=device, dtype=K.dtype)
            with torch.no_grad():
                Tplan = self.Sinkhorn_v1(K, mu, nu, max_iter)        # (B,N,M)


            Tplan = Tplan.to(X.dtype)

            # === 3) 行归一 p(n|m) 并做阈值，决定保留/聚合 ===
            row_sum = Tplan.sum(dim=2, keepdim=True).clamp_min(1e-9) # (B,N,1)
            p_row   = Tplan / row_sum                                 # (B,N,M)
            pmax    = p_row.max(dim=2).values                         # (B,N)
            # keep_mask = (pmax < thresh)                               # True=保留

            tau_q = torch.quantile(pmax.double(), keep_ratio, dim=1, keepdim=True)
            keep_mask = pmax < tau_q

            # 仅让“需要聚合”的行参与（其余行置零）
            # p_row_sel = p_row * (~keep_mask).unsqueeze(-1).float()    # (B,N,M)
            p_row_sel = p_row * (~keep_mask).unsqueeze(-1)
            # import pdb;pdb.set_trace()
            # p_row_sel = p_row

            # === 4) 软权重聚合到 anchors，并用 scaling 融合 ===
            # agg[m] = sum_n p(n|m)*X[n];  load[m] = sum_n p(n|m)
            agg  = torch.bmm(p_row_sel.transpose(1, 2), X)            # (B,M,D)
            load = p_row_sel.sum(dim=1, keepdim=False).unsqueeze(-1)  # (B,M,1)

            # new_anchors = (Y + scaling * agg) / (1.0 + scaling * load.clamp_min(1e-9))
            new_anchors = (Y + scaling * agg) / (1.0 + scaling * load)

            if return_plan:
                return new_anchors, keep_mask, Tplan
            else:
                return new_anchors, keep_mask

    def temporal_ota_merge(
        self,
                    image_feature,
                    img_index_mask_fn,
                    segments,
                    keep_ratio,
                    scaling,
                ):
                    all_image_tokens = []

                    for anchor_idx, seg_len in segments:
                        orig_anchors = (
                            image_feature[anchor_idx][img_index_mask_fn(anchor_idx)]
                            .unsqueeze(0)
                            .clone()
                        )
                        cur_anchors = orig_anchors.clone()
                        anchors_num = cur_anchors.shape[1]

                        # keep original anchor
                        all_image_tokens.append(orig_anchors[0])

                        if seg_len == 1:
                            continue

                        for inner_idx in range(1, seg_len):
                            cur_inner_img_feat = (
                                image_feature[anchor_idx + inner_idx][
                                    img_index_mask_fn(anchor_idx + inner_idx)
                                ]
                                .unsqueeze(0)
                                .clone()
                            )

                            cur_inner_token_num = cur_inner_img_feat.shape[1]

                            anchors_ts = torch.zeros(
                                (1, anchors_num),
                                device=cur_anchors.device,
                                dtype=cur_anchors.dtype,
                            )
                            sources_ts = torch.ones(
                                (1, cur_inner_token_num),
                                device=cur_anchors.device,
                                dtype=cur_anchors.dtype,
                            ) * inner_idx

                            cur_anchors, keep_index_next = self.ota_merge_N_to_M_time(
                                cur_anchors,
                                cur_inner_img_feat,
                                anchors_ts=anchors_ts,
                                sources_ts=sources_ts,
                                eps=self.eps,
                                keep_ratio=keep_ratio,
                                scaling=scaling,
                                max_iter=self.max_iter,
                                max_dt=self.max_dt,
                                sigma_t=self.sigma_t,
                            )

                            # residual tokens
                            all_image_tokens.append(
                                cur_inner_img_feat[0][keep_index_next[0]]
                            )

                        # merged anchor
                        all_image_tokens.append(cur_anchors[0])

                    return torch.cat(all_image_tokens, dim=0)


class _TrackedAOT(AOTCore):
    def __init__(self, *, eps, max_iter, sigma_t, max_dt):
        self.eps = eps
        self.max_iter = max_iter
        self.sigma_t = sigma_t
        self.max_dt = max_dt
        self.diagnostics = []

    def ota_merge_N_to_M_time(self, *args, **kwargs):
        requested_plan = kwargs.pop('return_plan', False)
        updated, keep, plan = super().ota_merge_N_to_M_time(
            *args, **kwargs, return_plan=True)
        if not torch.isfinite(plan).all() or not torch.isfinite(updated).all():
            raise FloatingPointError('nonfinite_transport_or_anchors')
        rows = plan.sum(dim=2)
        columns = plan.sum(dim=1)
        self.diagnostics.append({
            'sources': plan.shape[1], 'anchors': plan.shape[2],
            'kept': keep.sum(dim=1).tolist(),
            'row_marginal_max_error': (rows - 1.0 / plan.shape[1]).abs().max().item(),
            'column_marginal_max_error': (columns - 1.0 / plan.shape[2]).abs().max().item(),
        })
        return (updated, keep, plan) if requested_plan else (updated, keep)


@torch.no_grad()
def temporal_pool(tokens, *, eps=0.1, max_iter=100, keep_ratio=0.3,
                  scaling=1.0, sigma_t=1.5, max_dt=None):
    """Pool AOT's original/residual/updated token sequence for each sample.

    tokens: [B,W,N,C], already-completed latent frames in chronological order.
    Transport runs in FP32. Variable residual counts are handled per sample,
    without padding tokens contaminating the pooled query.
    """
    if tokens.ndim != 4 or min(tokens.shape) < 1:
        raise ValueError('Expected nonempty [B,W,N,C] tokens')
    if not (math.isfinite(eps) and eps > 0 and max_iter >= 1
            and 0 <= keep_ratio <= 1 and math.isfinite(scaling) and scaling >= 0
            and math.isfinite(sigma_t) and sigma_t > 0
            and (max_dt is None or (math.isfinite(max_dt) and max_dt >= 0))):
        raise ValueError('Invalid AOT parameters')
    if not torch.isfinite(tokens).all():
        raise FloatingPointError('nonfinite_recent_tokens')
    pooled, diagnostics = [], []
    for sample in tokens.float():
        core = _TrackedAOT(eps=eps, max_iter=max_iter, sigma_t=sigma_t, max_dt=max_dt)
        merged = core.temporal_ota_merge(
            image_feature=sample,
            img_index_mask_fn=lambda _: torch.ones(sample.shape[1], dtype=torch.bool,
                                                   device=sample.device),
            segments=[(0, sample.shape[0])], keep_ratio=keep_ratio, scaling=scaling)
        if not torch.isfinite(merged).all():
            raise FloatingPointError('nonfinite_merged_tokens')
        pooled.append(merged.mean(dim=0))
        diagnostics.append({'output_tokens': merged.shape[0], 'steps': core.diagnostics})
    return torch.stack(pooled), diagnostics
