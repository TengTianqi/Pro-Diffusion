"""MPRA-LegNet architecture (adapted from Penzar et al., 2023, Bioinformatics / human_legnet)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def reverse_complement(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


def initialize_weights(m: nn.Module) -> None:
    if isinstance(m, nn.Conv1d):
        n = m.kernel_size[0] * m.out_channels
        m.weight.data.normal_(0, math.sqrt(2 / n))
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0)
    elif isinstance(m, nn.BatchNorm1d):
        nn.init.constant_(m.weight.data, 1)
        nn.init.constant_(m.bias.data, 0)
    elif isinstance(m, nn.Linear):
        m.weight.data.normal_(0, 0.001)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0)


class SELayer(nn.Module):
    def __init__(self, inp: int, reduction: int = 4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(inp, int(inp // reduction)),
            nn.SiLU(),
            nn.Linear(int(inp // reduction), inp),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.size()
        y = x.view(b, c, -1).mean(dim=2)
        y = self.fc(y).view(b, c, 1)
        return x * y


class EffBlock(nn.Module):
    def __init__(self, in_ch: int, ks: int, resize_factor: int, activation, out_ch=None, se_reduction=None):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = in_ch if out_ch is None else out_ch
        self.resize_factor = resize_factor
        self.se_reduction = resize_factor if se_reduction is None else se_reduction
        inner_dim = in_ch * resize_factor

        self.block = nn.Sequential(
            nn.Conv1d(in_ch, inner_dim, kernel_size=1, padding="same", bias=False),
            nn.BatchNorm1d(inner_dim),
            activation(),
            nn.Conv1d(inner_dim, inner_dim, kernel_size=ks, groups=inner_dim, padding="same", bias=False),
            nn.BatchNorm1d(inner_dim),
            activation(),
            SELayer(inner_dim, reduction=self.se_reduction),
            nn.Conv1d(inner_dim, in_ch, kernel_size=1, padding="same", bias=False),
            nn.BatchNorm1d(in_ch),
            activation(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class LocalBlock(nn.Module):
    def __init__(self, in_ch: int, ks: int, activation, out_ch=None):
        super().__init__()
        out_ch = in_ch if out_ch is None else out_ch
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=ks, padding="same", bias=False),
            nn.BatchNorm1d(out_ch),
            activation(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualConcat(nn.Module):
    def __init__(self, fn: nn.Module):
        super().__init__()
        self.fn = fn

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        return torch.concat([self.fn(x, **kwargs), x], dim=1)


class MapperBlock(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Conv1d(in_features, out_features, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class LegNet(nn.Module):
    """Single-cell MPRA-LegNet convolutional architecture."""

    def __init__(
        self,
        in_ch: int = 4,
        stem_ch: int = 64,
        stem_ks: int = 11,
        ef_ks: int = 9,
        ef_block_sizes=(80, 96, 112, 128),
        pool_sizes=(2, 2, 2, 2),
        resize_factor: int = 4,
        activation=nn.SiLU,
    ):
        super().__init__()
        assert len(pool_sizes) == len(ef_block_sizes)
        self.stem = LocalBlock(in_ch=in_ch, out_ch=stem_ch, ks=stem_ks, activation=activation)

        blocks = []
        cur_in = stem_ch
        cur_out = stem_ch
        for pool_sz, cur_out in zip(pool_sizes, ef_block_sizes):
            blocks.append(
                nn.Sequential(
                    ResidualConcat(
                        EffBlock(
                            in_ch=cur_in,
                            out_ch=cur_in,
                            ks=ef_ks,
                            resize_factor=resize_factor,
                            activation=activation,
                        )
                    ),
                    LocalBlock(in_ch=cur_in * 2, out_ch=cur_out, ks=ef_ks, activation=activation),
                    nn.MaxPool1d(pool_sz) if pool_sz != 1 else nn.Identity(),
                )
            )
            cur_in = cur_out
        self.main = nn.Sequential(*blocks)
        self.mapper = MapperBlock(in_features=cur_out, out_features=cur_out * 2)
        self.head = nn.Sequential(
            nn.Linear(cur_out * 2, cur_out * 2),
            nn.BatchNorm1d(cur_out * 2),
            activation(),
            nn.Linear(cur_out * 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.main(x)
        x = self.mapper(x)
        x = F.adaptive_avg_pool1d(x, 1).squeeze(-1)
        return self.head(x).squeeze(-1)


def build_legnet(stem_ks: int = 11, ef_ks: int = 9) -> LegNet:
    model = LegNet(
        in_ch=4,
        stem_ch=64,
        stem_ks=stem_ks,
        ef_ks=ef_ks,
        ef_block_sizes=[80, 96, 112, 128],
        pool_sizes=[2, 2, 2, 2],
        resize_factor=4,
        activation=nn.SiLU,
    )
    model.apply(initialize_weights)
    return model
