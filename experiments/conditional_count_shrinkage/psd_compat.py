"""Compatibility patch for empty PSD attention sequences on recent PyTorch."""

from __future__ import annotations

import torch


def patch_empty_attention_assertion():
    from ps_diff.backbones.attention import AttentionPointEmb

    def forward(self, x_n):
        values = x_n.points
        mask = x_n.mask[:, :, 0].bool()
        if self.input_dim != self.embs_dim:
            values = self.initial_projection(values)
        values = values * mask[..., None]
        values = self.encoder_layer(src=values, src_key_padding_mask=~mask)
        nan_sequences = torch.isnan(values).any(dim=-1).any(dim=-1)
        if (nan_sequences & (mask.sum(-1) != 0)).any():
            raise AssertionError("NaN values occurred in a non-empty sequence")
        return torch.nan_to_num(values, nan=0.0)

    AttentionPointEmb.forward = forward
