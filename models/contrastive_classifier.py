"""ProBERT-RDC: Expression-aware denoising contrastive predictor with dual-path reconstruction.

Combines:
1. Multi-task expression regression across noisy and clean latent trajectories (CLS pooling).
2. Expression-aware cross-contrastive learning between clean and noisy representations.
3. Dual-path cosine reconstruction (denoising reconstruction + clean self-reconstruction).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.noise_aware_classifier import NoiseAwareClassifier, create_noise_aware_classifier


def reconstruction_loss(
    output_embeds: torch.Tensor,
    target_embeds: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    exclude_cls: bool = True,
) -> torch.Tensor:
    """Cosine distance reconstruction loss on non-CLS sequence positions."""
    if exclude_cls:
        output_embeds = output_embeds[:, 1:, :]
        target_embeds = target_embeds[:, 1:, :]
        if attention_mask is not None:
            attention_mask = attention_mask[:, 1:]

    output_norm = F.normalize(output_embeds, dim=-1)
    target_norm = F.normalize(target_embeds, dim=-1)
    cosine_dist = 1.0 - (output_norm * target_norm).sum(dim=-1)

    if attention_mask is not None:
        mask = attention_mask.float()
        return (cosine_dist * mask).sum() / (mask.sum() + 1e-8)
    return cosine_dist.mean()


def denoising_contrastive_loss(
    clean_embeds: torch.Tensor,
    noisy_embeds: torch.Tensor,
    temperature: float = 0.07,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Symmetric InfoNCE loss aligning clean and noisy views of the same sequence."""
    if clean_embeds.ndim == 3:
        batch_size, seq_len, _ = clean_embeds.shape
        device = clean_embeds.device
        clean_embeds = F.normalize(clean_embeds, dim=-1)
        noisy_embeds = F.normalize(noisy_embeds, dim=-1)
        mask = (
            torch.ones(batch_size, seq_len, device=device, dtype=torch.float)
            if attention_mask is None
            else attention_mask.float()
        )
        labels = torch.arange(batch_size, device=device)
        total_loss = torch.tensor(0.0, device=device)
        valid_positions = 0
        for pos in range(seq_len):
            m = mask[:, pos]
            if m.sum() == 0:
                continue
            sim = torch.matmul(clean_embeds[:, pos, :], noisy_embeds[:, pos, :].T) / temperature
            l_c2n = (F.cross_entropy(sim, labels, reduction="none") * m).sum() / (m.sum() + 1e-8)
            l_n2c = (F.cross_entropy(sim.T, labels, reduction="none") * m).sum() / (m.sum() + 1e-8)
            total_loss = total_loss + 0.5 * (l_c2n + l_n2c)
            valid_positions += 1
        return total_loss / max(valid_positions, 1)

    batch_size = clean_embeds.shape[0]
    device = clean_embeds.device
    clean_embeds = F.normalize(clean_embeds, dim=-1)
    noisy_embeds = F.normalize(noisy_embeds, dim=-1)
    sim = torch.matmul(clean_embeds, noisy_embeds.T) / temperature
    labels = torch.arange(batch_size, device=device)
    return 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))


def token_level_cross_intensity_contrastive_loss(
    clean_embeds: torch.Tensor,
    noisy_embeds: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
    positive_threshold: float = 0.5,
    negative_threshold: float = 1.5,
    return_stats: bool = False,
    exclude_diagonal: bool = False,
    attention_mask: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, int, int]]:
    """Token-level expression-aware symmetric contrastive loss across clean and noisy views."""
    batch_size, seq_len, _ = clean_embeds.shape
    device = clean_embeds.device

    clean_embeds = F.normalize(clean_embeds, dim=-1)
    noisy_embeds = F.normalize(noisy_embeds, dim=-1)
    mask = (
        torch.ones(batch_size, seq_len, device=device, dtype=torch.float)
        if attention_mask is None
        else attention_mask.float()
    )

    max_diff = torch.abs(labels.unsqueeze(1) - labels.unsqueeze(0)).max(dim=-1)[0]
    positive_mask = (max_diff < positive_threshold).float()
    negative_mask = (max_diff > negative_threshold).float()

    if exclude_diagonal:
        positive_mask.fill_diagonal_(0)
        negative_mask.fill_diagonal_(0)

    num_pos = int(positive_mask.sum().item())
    num_neg = int(negative_mask.sum().item())
    valid_mask = positive_mask + negative_mask

    total_loss = torch.tensor(0.0, device=device)
    valid_positions = 0

    for pos in range(seq_len):
        mask_pos = mask[:, pos]
        if mask_pos.sum() == 0:
            continue
        has_pos = positive_mask.sum(dim=1) > 0
        if has_pos.sum() == 0:
            continue

        sim = torch.matmul(clean_embeds[:, pos, :], noisy_embeds[:, pos, :].T) / temperature
        exp_sim = torch.exp(sim)
        pos_sum = (exp_sim * positive_mask).sum(dim=1)
        valid_sum = (exp_sim * valid_mask).sum(dim=1)
        loss_c2n = (
            -torch.log(pos_sum / (valid_sum + 1e-8) + 1e-8) * has_pos.float() * mask_pos
        ).sum() / ((has_pos.float() * mask_pos).sum() + 1e-8)

        exp_sim_t = exp_sim.T
        has_pos_t = positive_mask.sum(dim=0) > 0
        if has_pos_t.sum() > 0:
            pos_sum_t = (exp_sim_t * positive_mask.T).sum(dim=1)
            valid_sum_t = (exp_sim_t * valid_mask.T).sum(dim=1)
            loss_n2c = (
                -torch.log(pos_sum_t / (valid_sum_t + 1e-8) + 1e-8) * has_pos_t.float() * mask_pos
            ).sum() / ((has_pos_t.float() * mask_pos).sum() + 1e-8)
        else:
            loss_n2c = torch.tensor(0.0, device=device)

        total_loss = total_loss + 0.5 * (loss_c2n + loss_n2c)
        valid_positions += 1

    loss = total_loss / valid_positions if valid_positions > 0 else torch.tensor(0.0, device=device, requires_grad=True)
    if return_stats:
        return loss, num_pos, num_neg
    return loss


def cross_intensity_contrastive_loss(
    clean_embeds: torch.Tensor,
    noisy_embeds: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
    positive_threshold: float = 0.5,
    negative_threshold: float = 1.5,
    return_stats: bool = False,
    exclude_diagonal: bool = False,
    attention_mask: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, int, int]]:
    """Expression-aware contrastive loss supporting both [B, L, D] token-level and [B, D] pooled views."""
    if clean_embeds.ndim == 3 or noisy_embeds.ndim == 3:
        if clean_embeds.ndim == 2:
            clean_embeds = clean_embeds.unsqueeze(1)
        if noisy_embeds.ndim == 2:
            noisy_embeds = noisy_embeds.unsqueeze(1)
        return token_level_cross_intensity_contrastive_loss(
            clean_embeds,
            noisy_embeds,
            labels,
            temperature=temperature,
            positive_threshold=positive_threshold,
            negative_threshold=negative_threshold,
            return_stats=return_stats,
            exclude_diagonal=exclude_diagonal,
            attention_mask=attention_mask,
        )

    device = clean_embeds.device
    clean_embeds = F.normalize(clean_embeds, dim=-1)
    noisy_embeds = F.normalize(noisy_embeds, dim=-1)

    max_diff = torch.abs(labels.unsqueeze(1) - labels.unsqueeze(0)).max(dim=-1)[0]
    positive_mask = (max_diff < positive_threshold).float()
    negative_mask = (max_diff > negative_threshold).float()
    if exclude_diagonal:
        positive_mask.fill_diagonal_(0)
        negative_mask.fill_diagonal_(0)

    num_pos = int(positive_mask.sum().item())
    num_neg = int(negative_mask.sum().item())
    has_pos = positive_mask.sum(dim=1) > 0
    if has_pos.sum() == 0:
        loss = torch.tensor(0.0, device=device, requires_grad=True)
        return (loss, num_pos, num_neg) if return_stats else loss

    sim = torch.matmul(clean_embeds, noisy_embeds.mT) / temperature
    exp_sim = torch.exp(sim)
    valid_mask = positive_mask + negative_mask

    loss_c2n = (
        -torch.log((exp_sim * positive_mask).sum(dim=1) / ((exp_sim * valid_mask).sum(dim=1) + 1e-8) + 1e-8)
        * has_pos.float()
    ).sum() / (has_pos.sum() + 1e-8)

    exp_sim_t = exp_sim.T
    has_pos_t = positive_mask.sum(dim=0) > 0
    if has_pos_t.sum() > 0:
        loss_n2c = (
            -torch.log((exp_sim_t * positive_mask.T).sum(dim=1) / ((exp_sim_t * valid_mask.T).sum(dim=1) + 1e-8) + 1e-8)
            * has_pos_t.float()
        ).sum() / (has_pos_t.sum() + 1e-8)
    else:
        loss_n2c = torch.tensor(0.0, device=device)

    loss = 0.5 * (loss_c2n + loss_n2c)
    return (loss, num_pos, num_neg) if return_stats else loss


class ContrastiveProjector(nn.Module):
    """Two-layer MLP projection head for contrastive representation learning."""

    def __init__(self, input_dim: int = 768, hidden_dim: int = 768, output_dim: int = 256):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            b, l, d = x.shape
            return self.projector(x.reshape(-1, d)).reshape(b, l, -1)
        return self.projector(x)


class DenoisingContrastiveClassifier(nn.Module):
    """ProBERT-RDC model: NoiseAwareClassifier backbone + ContrastiveProjector head."""

    def __init__(
        self,
        dnabert_path: str,
        num_tasks: int = 3,
        hidden_dim: int = 768,
        time_embed_dim: int = 256,
        proj_dim: int = 256,
        dropout: float = 0.1,
        pooling_method: str = "cls",
        diffusion_word_embeddings: Optional[nn.Embedding] = None,
        freeze_embeddings: bool = True,
    ):
        super().__init__()
        self.num_tasks = num_tasks
        self.hidden_dim = hidden_dim
        self.proj_dim = proj_dim

        self.classifier = create_noise_aware_classifier(
            dnabert_path=dnabert_path,
            num_tasks=num_tasks,
            hidden_dim=hidden_dim,
            time_embed_dim=time_embed_dim,
            dropout=dropout,
            pooling_method=pooling_method,
            diffusion_word_embeddings=diffusion_word_embeddings,
            freeze_embeddings=freeze_embeddings,
        )
        self.projector = ContrastiveProjector(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            output_dim=proj_dim,
        )

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        return self.classifier(
            inputs_embeds=inputs_embeds,
            timesteps=timesteps,
            attention_mask=attention_mask,
            labels=labels,
        )

    def project(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.projector(hidden_states)

    @torch.no_grad()
    def predict_expression(
        self,
        inputs_embeds: torch.Tensor,
        timesteps: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.classifier.predict_expression(
            inputs_embeds=inputs_embeds,
            timesteps=timesteps,
            attention_mask=attention_mask,
        )

    def get_word_embeddings(self) -> torch.Tensor:
        return self.classifier.get_word_embeddings()


class DenoisingContrastiveTrainer:
    """Training step engine for ProBERT-RDC (diffusion + reconstruction) and ProBERT-R (clean_only)."""

    def __init__(
        self,
        model: DenoisingContrastiveClassifier,
        diffusion_timesteps: int = 2000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = "linear",
        temperature: float = 0.07,
        lambda_contrastive: float = 1.0,
        contrastive_mode: str = "reconstruction",
        intensity_weight: float = 0.5,
        positive_threshold: float = 0.5,
        negative_threshold: float = 1.5,
        augmentation_mode: str = "diffusion",
    ):
        self.model = model
        self.timesteps = diffusion_timesteps
        self.temperature = temperature
        self.lambda_contrastive = lambda_contrastive
        self.contrastive_mode = contrastive_mode
        self.intensity_weight = intensity_weight
        self.positive_threshold = positive_threshold
        self.negative_threshold = negative_threshold
        self.augmentation_mode = augmentation_mode

        if beta_schedule == "linear":
            betas = np.linspace(beta_start, beta_end, diffusion_timesteps)
        elif beta_schedule == "cosine":
            x = np.linspace(0, diffusion_timesteps, diffusion_timesteps + 1)
            alphas_cumprod = np.cos(((x / diffusion_timesteps) + 0.008) / 1.008 * np.pi / 2) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = np.clip(1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1]), 0.0001, 0.9999)
        else:
            raise ValueError(f"Unknown beta_schedule: {beta_schedule}")

        self.betas = torch.tensor(betas, dtype=torch.float32)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

    def _model_core(self) -> DenoisingContrastiveClassifier:
        return self.model.module if isinstance(self.model, nn.DataParallel) else self.model

    @staticmethod
    def _reduce_scalar(value: torch.Tensor) -> torch.Tensor:
        return value.mean() if isinstance(value, torch.Tensor) and value.dim() > 0 else value

    def add_noise(self, x_0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        device = x_0.device
        t = torch.clamp(t, 0, self.timesteps - 1)
        sqrt_a = self.sqrt_alphas_cumprod.to(device)[t]
        sqrt_1ma = self.sqrt_one_minus_alphas_cumprod.to(device)[t]
        while sqrt_a.ndim < x_0.ndim:
            sqrt_a = sqrt_a.unsqueeze(-1)
            sqrt_1ma = sqrt_1ma.unsqueeze(-1)
        return sqrt_a * x_0 + sqrt_1ma * torch.randn_like(x_0)

    def sample_timesteps(
        self,
        batch_size: int,
        device: torch.device,
        strategy: str = "uniform",
    ) -> torch.Tensor:
        if strategy == "uniform":
            return torch.randint(0, self.timesteps, (batch_size,), device=device)
        if strategy == "importance":
            u = torch.rand(batch_size, device=device)
            return torch.clamp((u**0.5 * self.timesteps).long(), 0, self.timesteps - 1)
        if strategy == "early_focus":
            return torch.randint(self.timesteps // 2, self.timesteps, (batch_size,), device=device)
        raise ValueError(f"Unknown timestep strategy: {strategy}")

    def training_step(
        self,
        clean_embeds: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        timestep_strategy: str = "uniform",
        clean_regression_weight: float = 0.5,
        num_noisy_samples: int = 3,
    ) -> Dict[str, torch.Tensor]:
        batch_size = clean_embeds.shape[0]
        device = clean_embeds.device

        if self.augmentation_mode == "diffusion":
            if num_noisy_samples > 1:
                noisy_list, t_list = [], []
                for _ in range(num_noisy_samples):
                    t_i = self.sample_timesteps(batch_size, device, strategy=timestep_strategy)
                    noisy_list.append(self.add_noise(clean_embeds, t_i))
                    t_list.append(t_i)
                noisy_embeds = torch.cat(noisy_list, dim=0)
                t = torch.cat(t_list, dim=0)
                clean_exp = clean_embeds.repeat(num_noisy_samples, 1, 1)
                labels_exp = labels.repeat(num_noisy_samples, 1)
                mask_exp = attention_mask.repeat(num_noisy_samples, 1) if attention_mask is not None else None
                eff_bs = batch_size * num_noisy_samples
            else:
                t = self.sample_timesteps(batch_size, device, strategy=timestep_strategy)
                noisy_embeds = self.add_noise(clean_embeds, t)
                clean_exp, labels_exp, mask_exp = clean_embeds, labels, attention_mask
                eff_bs = batch_size
        elif self.augmentation_mode == "clean_only":
            noisy_embeds = clean_embeds.clone()
            t = torch.zeros(batch_size, dtype=torch.long, device=device)
            clean_exp, labels_exp, mask_exp = clean_embeds, labels, attention_mask
            eff_bs = batch_size
        else:
            raise ValueError(f"Unknown augmentation_mode: {self.augmentation_mode}")

        t_zero = torch.zeros(eff_bs, dtype=torch.long, device=device)
        out_clean = self.model(
            inputs_embeds=clean_exp,
            timesteps=t_zero,
            attention_mask=mask_exp,
            labels=labels_exp,
        )
        repr_clean = out_clean["hidden_states"]
        reg_clean = self._reduce_scalar(out_clean["loss"])

        if self.augmentation_mode == "clean_only":
            out_noisy = out_clean
            repr_noisy = repr_clean
            reg_noisy = reg_clean
            regression_loss = reg_clean
        else:
            out_noisy = self.model(
                inputs_embeds=noisy_embeds,
                timesteps=t,
                attention_mask=mask_exp,
                labels=labels_exp,
            )
            repr_noisy = out_noisy["hidden_states"]
            reg_noisy = self._reduce_scalar(out_noisy["loss"])
            regression_loss = (reg_noisy + clean_regression_weight * reg_clean) / (
                1.0 + clean_regression_weight
            )

        loss_details: Dict[str, torch.Tensor | int] = {}
        if self.lambda_contrastive <= 0.0:
            contrastive_loss = torch.tensor(0.0, device=device)
        else:
            proj_clean = self._model_core().project(repr_clean)
            proj_noisy = self._model_core().project(repr_noisy)
            excl_diag = self.augmentation_mode == "clean_only"

            if self.contrastive_mode == "reconstruction":
                intensity_loss, pos_pairs, neg_pairs = cross_intensity_contrastive_loss(
                    proj_clean,
                    proj_noisy,
                    labels_exp,
                    temperature=self.temperature,
                    positive_threshold=self.positive_threshold,
                    negative_threshold=self.negative_threshold,
                    return_stats=True,
                    exclude_diagonal=excl_diag,
                    attention_mask=mask_exp,
                )
                self_recon = reconstruction_loss(
                    repr_clean, clean_exp, attention_mask=mask_exp, exclude_cls=True
                )
                if excl_diag:
                    recon_loss = self_recon
                else:
                    denoise_recon = reconstruction_loss(
                        repr_noisy, clean_exp, attention_mask=mask_exp, exclude_cls=True
                    )
                    recon_loss = 0.7 * denoise_recon + 0.3 * self_recon
                    loss_details["denoise_recon_loss"] = denoise_recon
                contrastive_loss = (
                    self.intensity_weight * intensity_loss + (1.0 - self.intensity_weight) * recon_loss
                )
                loss_details.update(
                    {
                        "intensity_loss": intensity_loss,
                        "self_recon_loss": self_recon,
                        "positive_pairs": pos_pairs,
                        "negative_pairs": neg_pairs,
                    }
                )
            elif self.contrastive_mode == "denoising":
                contrastive_loss = denoising_contrastive_loss(
                    proj_clean, proj_noisy, temperature=self.temperature, attention_mask=mask_exp
                )
            elif self.contrastive_mode == "intensity":
                contrastive_loss, pos_pairs, neg_pairs = cross_intensity_contrastive_loss(
                    proj_clean,
                    proj_noisy,
                    labels_exp,
                    temperature=self.temperature,
                    positive_threshold=self.positive_threshold,
                    negative_threshold=self.negative_threshold,
                    return_stats=True,
                    exclude_diagonal=excl_diag,
                    attention_mask=mask_exp,
                )
                loss_details.update({"positive_pairs": pos_pairs, "negative_pairs": neg_pairs})
            elif self.contrastive_mode == "combined":
                d_loss = denoising_contrastive_loss(
                    proj_clean, proj_noisy, temperature=self.temperature, attention_mask=mask_exp
                )
                i_loss, pos_pairs, neg_pairs = cross_intensity_contrastive_loss(
                    proj_clean,
                    proj_noisy,
                    labels_exp,
                    temperature=self.temperature,
                    positive_threshold=self.positive_threshold,
                    negative_threshold=self.negative_threshold,
                    return_stats=True,
                    exclude_diagonal=excl_diag,
                    attention_mask=mask_exp,
                )
                contrastive_loss = (1.0 - self.intensity_weight) * d_loss + self.intensity_weight * i_loss
                loss_details.update({"positive_pairs": pos_pairs, "negative_pairs": neg_pairs})
            else:
                raise ValueError(f"Unknown contrastive_mode: {self.contrastive_mode}")

        total_loss = self._reduce_scalar(regression_loss + self.lambda_contrastive * contrastive_loss)
        result = {
            "total_loss": total_loss,
            "regression_loss": self._reduce_scalar(regression_loss),
            "regression_loss_clean": reg_clean,
            "regression_loss_noisy": reg_noisy,
            "contrastive_loss": self._reduce_scalar(contrastive_loss),
            "logits": out_noisy["logits"],
            "logits_clean": out_clean["logits"],
            "timesteps": t,
        }
        result.update(loss_details)
        return result


def create_contrastive_classifier(
    dnabert_path: str,
    num_tasks: int = 3,
    hidden_dim: int = 768,
    time_embed_dim: int = 256,
    proj_dim: int = 256,
    dropout: float = 0.1,
    pooling_method: str = "cls",
    diffusion_word_embeddings: Optional[nn.Embedding] = None,
    freeze_embeddings: bool = True,
) -> DenoisingContrastiveClassifier:
    return DenoisingContrastiveClassifier(
        dnabert_path=dnabert_path,
        num_tasks=num_tasks,
        hidden_dim=hidden_dim,
        time_embed_dim=time_embed_dim,
        proj_dim=proj_dim,
        dropout=dropout,
        pooling_method=pooling_method,
        diffusion_word_embeddings=diffusion_word_embeddings,
        freeze_embeddings=freeze_embeddings,
    )
