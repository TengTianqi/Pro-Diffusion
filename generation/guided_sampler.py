"""Predictor-guided Langevin reverse diffusion sampler (Pro-Diffusion final protocol).

At each reverse step t = T-1, ..., 0:
1. Sample x_t ~ N(mu_theta(x_{t+1}, t), sigma_t^2 I) from the trained latent denoiser.
2. Refine x_t via K Adagrad Langevin updates minimizing:
     L_total = s(t) * L_DE(x_t, t) + lambda_c * L_con(x_t) + lambda_p * L_prior(x_t; mu_theta, sigma_t)
   where:
     - L_DE    = -(w_enc * y_target - w_sup * max_{j != target} y_j)   (explicit off-target suppression)
     - L_con   = mean_i min_{v in V} ||x_{t,i} - E(v)||_2^2            (token-manifold consistency)
     - L_prior = mean((mu_theta - x_t)^2 / sigma_t)                    (diffusion prior anchoring)
3. After t = 0, decode discrete BPE token IDs via exact nearest-neighbor (k-NN) projection
   onto the frozen DNABERT-2 vocabulary embedding table.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from models.diffusion_lm.diffusion_process import DLMGaussianDiffusion
from models.diffusion_lm.external_embedding import ExternalWordEmbedding
from models.diffusion_lm.transformer_denoiser import DLMTransformerDenoiser
from models.noise_aware_classifier import NoiseAwareClassifier


class ProDiffusionGuidedSampler:
    """Uncalibrated predictor-guided latent diffusion sampler with off-target suppression."""

    def __init__(
        self,
        denoiser: DLMTransformerDenoiser,
        diffusion: DLMGaussianDiffusion,
        external_embed: ExternalWordEmbedding,
        classifier: NoiseAwareClassifier,
        *,
        target_celltype: int = 0,
        cell_names: Sequence[str] = ("JURKAT", "K562", "THP1"),
        guidance_scale: float = 5.0,
        encourage_weight: float = 1.0,
        suppress_weight: float = 1.0,
        langevin_steps: int = 5,
        step_size: float = 0.05,
        realism_coef: float = 0.1,
        logp_coef: float = 0.001,
        guidance_schedule: str = "linear",
        guidance_end_step: int = 0,
        noise_scale: float = 0.0,
        rdc_diffusion_timesteps: int = 2000,
    ):
        self.denoiser = denoiser
        self.diffusion = diffusion
        self.external_embed = external_embed
        self.classifier = classifier

        self.target_celltype = int(target_celltype)
        self.cell_names = list(cell_names)
        self.num_celltypes = len(self.cell_names)

        self.guidance_scale = float(guidance_scale)
        self.encourage_weight = float(encourage_weight)
        self.suppress_weight = float(suppress_weight)
        self.langevin_steps = int(langevin_steps)
        self.step_size = float(step_size)
        self.realism_coef = float(realism_coef)
        self.logp_coef = float(logp_coef)
        self.guidance_schedule = guidance_schedule
        self.guidance_end_step = int(guidance_end_step)
        self.noise_scale = float(noise_scale)
        self.rdc_diffusion_timesteps = int(rdc_diffusion_timesteps)

    def get_guidance_weight(self, t: int) -> float:
        """Compute normalized guidance weight in [0, 1] at timestep t."""
        if t < self.guidance_end_step:
            return 0.0
        upper_t = self.diffusion.timesteps - 1
        total_steps = max(upper_t - self.guidance_end_step + 1, 1)
        progress = (t - self.guidance_end_step) / total_steps

        if self.guidance_schedule == "constant":
            return 1.0
        if self.guidance_schedule == "linear":
            return float(progress)
        if self.guidance_schedule == "cosine":
            return float(0.5 * (1.0 + np.cos((1.0 - progress) * np.pi)))
        if self.guidance_schedule == "sqrt":
            return float(np.sqrt(max(progress, 0.0)))
        raise ValueError(f"Unknown guidance_schedule: {self.guidance_schedule}")

    def _map_classifier_timestep(self, t: int) -> int:
        if self.rdc_diffusion_timesteps == self.diffusion.timesteps:
            return int(t)
        denom = max(self.diffusion.timesteps - 1, 1)
        return int(round(t * (self.rdc_diffusion_timesteps - 1) / denom))

    def langevin_refine(
        self,
        x: torch.Tensor,
        t: int,
        mean: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        """Perform K Adagrad Langevin refinement steps on latent embeddings x."""
        weight = self.get_guidance_weight(t)
        if weight <= 0.0 or self.langevin_steps <= 0 or self.guidance_scale <= 0.0:
            return x

        adaptive_scale = self.guidance_scale * weight
        x_param = nn.Parameter(x.clone())
        batch_size = x.shape[0]
        device = x.device
        t_cls = torch.full((batch_size,), self._map_classifier_timestep(t), device=device, dtype=torch.long)

        word_embeds = self.external_embed.weight.detach()
        other_indices = [idx for idx in range(self.num_celltypes) if idx != self.target_celltype]
        optimizer = torch.optim.Adagrad([x_param], lr=self.step_size)

        for step_idx in range(self.langevin_steps):
            optimizer.zero_grad()

            logits = self.classifier(inputs_embeds=x_param, timesteps=t_cls)["logits"]
            target_expr = logits[:, self.target_celltype]
            max_other_expr = logits[:, other_indices].max(dim=1)[0]
            de_score = self.encourage_weight * target_expr - self.suppress_weight * max_other_expr
            classifier_loss = -de_score.mean()

            if sigma.mean() > 0:
                prior_loss = self.logp_coef * ((mean - x_param) ** 2 / sigma).mean()
            else:
                prior_loss = self.logp_coef * ((mean - x_param) ** 2).mean()

            x_flat = x_param.view(-1, x_param.shape[-1])
            min_dists = torch.cdist(x_flat, word_embeds, p=2).min(dim=-1)[0]
            consistency_loss = self.realism_coef * (min_dists ** 2).mean()

            total_loss = adaptive_scale * classifier_loss + consistency_loss + prior_loss
            total_loss.backward(retain_graph=(step_idx < self.langevin_steps - 1))
            optimizer.step()

            if self.noise_scale > 0.0:
                x_param.data = x_param.data + torch.randn_like(x_param.data) * self.noise_scale * sigma.mean().item()

        return x_param.data.detach()

    @torch.no_grad()
    def sample_batch(
        self,
        batch_size: int,
        seq_len: int = 62,
        *,
        progress: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, np.ndarray]]:
        """Run full guided reverse diffusion from t = T-1 down to t = 0."""
        device = next(self.denoiser.parameters()).device
        emb_dim = self.external_embed.embedding_dim
        x = torch.randn(batch_size, seq_len, emb_dim, device=device)

        timesteps = range(self.diffusion.timesteps - 1, -1, -1)
        if progress:
            timesteps = tqdm(timesteps, desc=f"Sampling ({self.cell_names[self.target_celltype]})")

        for i in timesteps:
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
            mean, variance, _ = self.diffusion.p_mean_variance(
                self.denoiser, x, t, clip_denoised=True
            )
            sigma = torch.sqrt(variance)
            noise = torch.randn_like(x) if i > 0 else 0.0
            x = mean + sigma * noise

            if self.get_guidance_weight(i) > 0.0:
                with torch.enable_grad():
                    x = self.langevin_refine(x, i, mean, sigma)

        t_zero = torch.zeros(batch_size, device=device, dtype=torch.long)
        final_preds = self.classifier(inputs_embeds=x, timesteps=t_zero)["logits"].cpu().numpy()
        return x, {"final_predictions": final_preds}


@torch.no_grad()
def round_embeddings_knn(embeddings: torch.Tensor, word_embeddings: torch.Tensor) -> torch.Tensor:
    """Decode continuous latent embeddings [B, L, D] into discrete token IDs [B, L] via L2 k-NN."""
    batch_size, seq_len, dim = embeddings.shape
    dists = torch.cdist(embeddings.reshape(-1, dim), word_embeddings, p=2)
    return dists.argmin(dim=-1).view(batch_size, seq_len)


def tokens_to_sequences(token_ids: torch.Tensor, tokenizer) -> List[str]:
    """Decode BPE token IDs into contiguous ACGT DNA strings."""
    sequences: List[str] = []
    for ids in token_ids:
        decoded = tokenizer.decode(ids.tolist(), skip_special_tokens=True)
        sequences.append(decoded.replace(" ", "").upper())
    return sequences
