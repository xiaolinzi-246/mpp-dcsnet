"""Factorized sampling and reconstruction."""

import time

import torch
import torch.nn.functional as F

from .keying import make_variant
from .model import H, MPP_DCSNet, batch_correct_torch


class MatrixFreeDeploy(MPP_DCSNet):
    """Apply the sensing operator without materializing per-block Gram matrices."""

    def client_sampling(self, image_batch, mask_batch, r_avg):
        b, c, h, w = image_batch.shape
        l = (h // self.B) * (w // self.B)
        L = b * l

        key_tensors = self.generate_key(b, image_batch.device)
        image_batch_centered = image_batch - 0.5

        mask_unfold = F.unfold(mask_batch, self.B, stride=self.B)
        block_scores = torch.mean(mask_unfold, 1)
        w_j = torch.clamp((block_scores - 0.2) / (0.6 - 0.2), min=0, max=1)
        is_private = (block_scores > 0.2).float().view(L, 1, 1)

        with torch.no_grad():
            channel_std = torch.std(image_batch, dim=1, keepdim=True).mean(
                dim=[2, 3], keepdim=True
            )
            is_gray_mask = channel_std < 1e-2

        m, _ = self.generate_noise_map(key_tensors, [b, c, h, w], is_gray_mask, L)
        s_shift_vals = self.key2shift(key_tensors)

        overall_privacy_ratio = mask_batch.mean()
        r_base, r_max = (0.3, 0.5) if overall_privacy_ratio > 0.3 else (0.2, 0.4)
        block_rates = (r_base + w_j * (r_max - r_base)).reshape(b, l)
        target_sum = r_avg * l * self.N
        Q_unfold = batch_correct_torch(block_rates * self.N, target_sum, self.N)

        q_stack = Q_unfold.reshape(-1, 1).repeat(1, self.N)
        row_mask = F.relu(q_stack - self.index_mask.to(q_stack.device) + 1.0).sign()

        block_stack = (
            F.unfold(image_batch_centered, self.B, stride=self.B)
            .view(b, c, self.N, l)
            .permute(0, 3, 2, 1)
            .reshape(L, self.N, c)
        )
        s_rep_channel = s_shift_vals.repeat_interleave(l, dim=0).view(L, 1, c)
        perturbed_block_stack = (
            block_stack
            + (s_rep_channel * is_private)
            + torch.where(is_private.bool(), m, torch.zeros_like(m))
        )

        y = self.Phi.matmul(perturbed_block_stack) * row_mask.unsqueeze(2)

        mask_bool = row_mask.bool().unsqueeze(2).expand_as(y)

        y_compressed = y[mask_bool]

        return {
            "y": y_compressed,
            "Q_unfold": Q_unfold,
            "key": key_tensors,
            "shape_info": [b, c, h, w],
            "is_gray_mask": is_gray_mask,
            "is_private": is_private,
            "r_avg": r_avg,
        }

    def server_reconstruction(self, pkg, user_type="A", rand_modes=None):
        started = time.perf_counter()
        b, c, h, w = pkg["shape_info"]
        n, block = self.N, self.B
        l = h // block * (w // block)
        rows = torch.arange(n, device=pkg["y"].device)[None] < pkg["Q_unfold"].reshape(
            -1, 1
        )
        y = torch.zeros(b * l, n, c, device=pkg["y"].device)
        y[rows[:, :, None].expand_as(y)] = pkg["y"]
        phi_y = self.Phi.T.matmul(y)
        ratio = F.interpolate(
            (pkg["Q_unfold"] / n).view(b, 1, h // block, w // block),
            scale_factor=block,
            mode="nearest",
        )
        if user_type == "B" and pkg.get("key") is None:
            raise ValueError("User B requires a key")
        key = pkg["key"] if user_type == "B" else None
        noise = None
        if user_type == "B":
            _, noise = self.generate_noise_map(
                key, pkg["shape_info"], pkg["is_gray_mask"], b * l
            )
        phases = self.RS_B if user_type == "B" else self.RS_A
        modes = [0] * self.phase_num if rand_modes is None else rand_modes
        x = phi_y
        for j, phase in enumerate(phases):
            normal_x = self.Phi.T.matmul(self.Phi.matmul(x) * rows[:, :, None])
            x = x - phase.rho * (normal_x - phi_y)
            x = F.fold(
                x.view(b, l, n, c).permute(0, 3, 2, 1).reshape(b, c * n, l),
                (h, w),
                block,
                stride=block,
            )
            rotated = H(x, modes[j])
            features = [rotated, phase.E(H(ratio, modes[j]))]
            if noise is not None:
                features.append(H(noise, modes[j]))
            if key is not None and phase.key_embed is not None:
                key_map = phase.key_embed(key).view(b, -1, 1, 1).expand(-1, -1, h, w)
                features.append(H(key_map, modes[j]))
            x = H(rotated + phase.P(torch.cat(features, 1)), modes[j], inv=True)
            if j < self.phase_num - 1:
                x = F.unfold(x, block, stride=block).view(b, c, n, l)
                x = x.permute(0, 3, 2, 1).reshape(b * l, n, c)
        x = (x + 0.5).clamp(0, 1)
        gray = pkg["is_gray_mask"].view(b, 1, 1, 1)
        x = torch.where(gray, x.mean(1, keepdim=True).repeat(1, c, 1, 1), x)
        return x, time.perf_counter() - started


KeyedDeploy = make_variant(MatrixFreeDeploy)
