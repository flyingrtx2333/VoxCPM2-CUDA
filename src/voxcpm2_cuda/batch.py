"""Fixed-width, reference-only decoding for the pinned VoxCPM2 architecture.

Prefill and VAE decoding stay per utterance. Both language models and the
diffusion solver share one graph per width. Every row has its own RoPE index,
key visibility, stop decision, guidance and CUDA random number generator.
"""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .engine import Replay


@dataclass(frozen=True)
class Row:
    tokens: list
    reference: torch.Tensor
    seed: int
    cfg: float
    limit: int


class Guidance:
    """Implement the scalar multiplication in upstream solve_euler per example."""

    def __init__(self, scales):
        self.scales = scales

    def __mul__(self, delta):
        # A BF16 vector of scales would round 2.05 before multiplying. Upstream
        # uses Python floats, so accumulate in FP32 and round the product once.
        return (self.scales * delta.float()).to(delta.dtype)


def cache_view(cache, width, length):
    """Borrow full-context storage while the owner thread runs a batch."""
    kv = cache.kv_cache
    _, layers, _, heads, _, dim = kv.shape
    count = 2 * layers * width * heads * length * dim
    if count > kv.numel() or not kv.is_contiguous():
        raise ValueError("Not enough contiguous full-context KV storage")
    return kv.view(-1)[:count].view(2, layers, width, heads, length, dim)


def write_prefix(cache, row, layers):
    for index, (k, v) in enumerate(layers):
        cache[0, index, row, :, : k.size(2)].copy_(k[0])
        cache[1, index, row, :, : v.size(2)].copy_(v[0])


def prefill(m, row, index, caches):
    # Upstream reference-only layout: ref_start, audio, ref_end, text, audio_start.
    ids, features, _, audio = m._make_ref_prefix(row.reference, torch.device("cpu"))
    suffix = torch.tensor([*row.tokens, m.audio_start_token], dtype=torch.long)
    tokens = torch.cat((ids, suffix)).to(m.device)[None]
    mask = F.pad(audio, (0, len(suffix))).to(m.device)[None, :, None]
    features = F.pad(features, (0, 0, 0, 0, 0, len(suffix))).to(m.device, m._dtype())[
        None
    ]
    embedded = m.enc_to_lm_proj(m.feat_encoder(features))
    cfg = m.config.lm_config
    text = m.base_lm.embed_tokens(tokens) * (cfg.scale_emb if cfg.use_mup else 1.0)
    inputs = (1 - mask) * text + mask * embedded
    hidden, kv = m.base_lm(inputs_embeds=inputs, is_causal=True)
    write_prefix(caches[0], index, kv)
    hidden = m.fsq_layer(hidden) * mask + hidden * (1 - mask)
    inputs = m.fusion_concat_proj(torch.cat((hidden, mask * embedded), dim=-1))
    residual, kv = m.residual_lm(inputs_embeds=inputs, is_causal=True)
    write_prefix(caches[1], index, kv)
    return hidden[:, -1], residual[:, -1], features[:, -1], tokens.size(1)


def attention(attn, x, rotary, pos, mask, keys, values):
    from voxcpm.modules.minicpm4.model import apply_rotary_pos_emb

    def project(proj):
        return proj(x).view(x.size(0), -1, 1, attn.head_dim)

    q, k, v = project(attn.q_proj), project(attn.k_proj), project(attn.v_proj)
    if rotary is not None:
        q, k = apply_rotary_pos_emb(q, k, *rotary)
    index = pos.expand_as(k)
    keys.scatter_(2, index, k)
    values.scatter_(2, index, v)
    out = F.scaled_dot_product_attention(
        q, keys, values, attn_mask=mask, enable_gqa=True
    )
    return attn.o_proj(out.reshape(x.size(0), -1))


def lm_step(lm, x, pos, mask, cache):
    rotary = None
    if lm.rope_emb is not None:
        rotary = tuple(v[:, None, None, :] for v in lm.rope_emb(pos.flatten()))
    for i, layer in enumerate(lm.layers):
        # MiniCPM4 scales each residual branch only for muP models.
        scale = (
            layer.scale_depth / layer.num_hidden_layers**0.5 if layer.use_mup else 1.0
        )
        delta = attention(
            layer.self_attn,
            layer.input_layernorm(x),
            rotary,
            pos,
            mask,
            cache[0, i],
            cache[1, i],
        )
        x = x + delta * scale
        x = x + layer.mlp(layer.post_attention_layernorm(x)) * scale
    return lm.norm(x)


def finish_lengths(done, stops, limits, step):
    """Keep the first end position. Upstream checks the stop head after i > 2."""
    for index, flag in enumerate(stops):
        if not done[index] and ((step > 2 and flag == 1) or step + 1 >= limits[index]):
            done[index] = step + 1


class Decoder:
    def __init__(self, engine, width):
        self.m = engine.m
        self.length = engine.policy.short_length
        self.caches = [cache_view(kv, width, self.length) for kv in engine.full]
        self.replay = Replay(self.frame, 1, capture_context=engine.capture_context)

    def frame(self, h, r, cond, position, noise, cfg):
        m = self.m
        mu = torch.cat((m.lm_to_dit_proj(h), m.res_to_dit_proj(r)), dim=-1)
        span = torch.linspace(1, 0, 13, device=h.device, dtype=h.dtype)
        span = span + (torch.cos(torch.pi / 2 * span) - 1 + span)
        pred = m.feat_decoder.solve_euler(
            x=noise,
            t_span=span,
            mu=mu,
            cond=cond.transpose(1, 2).contiguous(),
            cfg_value=Guidance(cfg),
            use_cfg_zero_star=True,
        ).transpose(1, 2)
        embed = m.enc_to_lm_proj(m.feat_encoder(pred.unsqueeze(1)))[:, 0]
        stop = m.stop_head(m.stop_actn(m.stop_proj(h))).argmax(dim=-1)
        # Rows already finished can keep running, but must never address past
        # the end of their slot while a longer neighbour is finishing.
        pos = position.clamp_max(self.length - 1).view(-1, 1, 1, 1)
        visible = torch.arange(self.length, device=h.device) <= pos
        h = m.fsq_layer(lm_step(m.base_lm, embed, pos, visible, self.caches[0]))
        mix = m.fusion_concat_proj(torch.cat((h, embed), dim=-1))
        r = lm_step(m.residual_lm, mix, pos, visible, self.caches[1])
        return h, r, pred, stop

    def run(self, rows):
        m = self.m
        for kv in self.caches:
            kv.zero_()
        prefixes = [prefill(m, row, i, self.caches) for i, row in enumerate(rows)]
        hs, rs, conds, offsets = zip(*prefixes)
        h, r, cond = torch.cat(hs), torch.cat(rs), torch.cat(conds)
        pos = torch.tensor(offsets, device=h.device, dtype=torch.long)
        cfg = torch.tensor([v.cfg for v in rows], device=h.device, dtype=torch.float32)[
            :, None, None
        ]
        rng = [torch.Generator(device=h.device).manual_seed(v.seed) for v in rows]
        limits = [min(6 * len(v.tokens) + 10, v.limit) for v in rows]
        done = [0] * len(rows)
        patches = []
        for step in range(max(limits)):
            noise = torch.cat(
                [
                    torch.randn(
                        (1, m.feat_decoder.in_channels, m.patch_size),
                        device=h.device,
                        dtype=h.dtype,
                        generator=g,
                    )
                    for g in rng
                ]
            )
            h, r, cond, stop = self.replay(h, r, cond, pos, noise, cfg)
            patches.append(cond)
            pos.add_(1)
            finish_lengths(done, stop.tolist(), limits, step)
            if all(done):
                break

        features = torch.stack(patches, dim=1)
        waves = []
        for i, length in enumerate(done):
            latent = features[i : i + 1, :length].flatten(1, 2).transpose(1, 2)
            wav = m.audio_vae.decode(latent.float())
            waves.append(wav[0, 0].cpu().numpy())
        return waves
