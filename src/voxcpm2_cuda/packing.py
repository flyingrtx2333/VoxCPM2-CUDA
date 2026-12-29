"""Optional projection packing for frozen, bias-free VoxCPM2 LocDiT layers."""

from contextlib import contextmanager

import torch
from torch import nn


class Projection:
    def __init__(self, layers):
        self.layers = layers
        self.sizes = [layer.out_features for layer in layers]
        self.weight = torch.cat([layer.weight.detach() for layer in layers])
        # Preserve state_dict names and the original eager code path. Each
        # original projection becomes a view into the only copy of the weights.
        for layer, part in zip(layers, self.weight.split(self.sizes)):
            layer.weight = nn.Parameter(part, requires_grad=False)
        self.source = self.parts = None

    def apply(self, index, x):
        if index == 0:
            self.source = x
            self.parts = nn.functional.linear(x, self.weight).split(self.sizes, dim=-1)
        elif x is not self.source:
            raise RuntimeError("Unexpected input sharing in LocDiT projections")
        result = self.parts[index]
        if index == len(self.layers) - 1:
            self.source = self.parts = None
        return result


class PackedDiT:
    def __init__(self, model):
        groups = []
        for layer in model.feat_decoder.estimator.decoder.layers:
            a, f = layer.self_attn, layer.mlp
            groups.extend([(a.q_proj, a.k_proj, a.v_proj), (f.gate_proj, f.up_proj)])
        if any(
            type(p) is not nn.Linear or p.bias is not None for g in groups for p in g
        ):
            raise ValueError("Packing requires unmodified bias-free linear layers")
        self.groups = [Projection(g) for g in groups]

    @contextmanager
    def capture(self):
        # Bind only for capture/warmup. The graph keeps the packed operation,
        # and normal PyTorch inference keeps the original projection calls.
        saved = {}
        try:
            for group in self.groups:
                for index, layer in enumerate(group.layers):
                    saved[layer] = vars(layer).get("forward")
                    layer.forward = lambda x, g=group, i=index: g.apply(i, x)
            yield
        finally:
            for layer, forward in saved.items():
                if forward is None:
                    del layer.forward
                else:
                    layer.forward = forward
            for group in self.groups:
                group.source = group.parts = None
