"""Continuous Gaussian diffusion process over DNABERT-2 token embeddings."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DLMGaussianDiffusion:
    """Linear/cosine Gaussian diffusion process with rescaled MSE training objective."""

    def __init__(
        self,
        timesteps: int = 2000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = "linear",
        rescale_timesteps: bool = True,
        rescale_mse: bool = True,
        device: str = "cuda",
    ):
        self.timesteps = timesteps
        self.rescale_timesteps = rescale_timesteps
        self.rescale_mse = rescale_mse
        self.device = device

        if beta_schedule == "linear":
            betas = torch.linspace(beta_start, beta_end, timesteps)
        elif beta_schedule == "cosine":
            steps = timesteps + 1
            x = torch.linspace(0, timesteps, steps)
            alphas_cumprod = torch.cos(((x / timesteps) + 0.008) / 1.008 * math.pi / 2) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            betas = torch.clamp(betas, 0.0001, 0.9999)
        else:
            raise ValueError(f"Unknown beta_schedule: {beta_schedule}")

        self.betas = betas.to(device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)

        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef1 = (
            self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1.0 - self.alphas_cumprod)
        )

    def scale_timesteps(self, t: torch.Tensor) -> torch.Tensor:
        if self.rescale_timesteps:
            return t.float() * (1000.0 / self.timesteps)
        return t.float()

    def _extract(self, a: torch.Tensor, t: torch.Tensor, x_shape: Tuple) -> torch.Tensor:
        batch_size = t.shape[0]
        out = a.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_a = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_1ma = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        return sqrt_a * x_start + sqrt_1ma * noise

    def predict_xstart_from_eps(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        eps: torch.Tensor,
        clip_denoised: bool = True,
    ) -> torch.Tensor:
        sqrt_a = self._extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_1ma = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        pred_x0 = (x_t - sqrt_1ma * eps) / sqrt_a
        if clip_denoised:
            pred_x0 = pred_x0.clamp(-1.0, 1.0)
        return pred_x0

    def q_posterior_mean_variance(
        self,
        x_start: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = (
            self._extract(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + self._extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        var = self._extract(self.posterior_variance, t, x_t.shape)
        return mean, var

    def p_mean_variance(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        model_kwargs: Optional[dict] = None,
        clip_denoised: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        model_kwargs = model_kwargs or {}
        eps_pred = model(x_t, self.scale_timesteps(t), **model_kwargs)
        pred_x0 = self.predict_xstart_from_eps(x_t, t, eps_pred, clip_denoised=clip_denoised)
        mean, var = self.q_posterior_mean_variance(pred_x0, x_t, t)
        return mean, var, pred_x0

    def compute_mse_loss(
        self,
        model: nn.Module,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        model_kwargs: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute rescaled noise-prediction MSE loss and predicted x0."""
        model_kwargs = model_kwargs or {}
        if noise is None:
            noise = torch.randn_like(x_start)
        x_t = self.q_sample(x_start, t, noise)
        eps_pred = model(x_t, self.scale_timesteps(t), **model_kwargs)
        mse = F.mse_loss(eps_pred, noise)
        if self.rescale_mse:
            mse = mse * (self.timesteps / 1000.0)
        pred_x0 = self.predict_xstart_from_eps(x_t, t, eps_pred, clip_denoised=False)
        return mse, pred_x0
