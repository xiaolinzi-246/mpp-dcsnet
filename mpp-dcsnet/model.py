import torch
import torch.nn.functional as F
from torch import nn


def H(img, mode, inv=False):
    if inv:
        mode = [0, 1, 2, 5, 4, 3, 6, 7][mode]
    if mode == 0:
        return img
    elif mode == 1:
        return img.rot90(1, [2, 3]).flip([2])
    elif mode == 2:
        return img.flip([2])
    elif mode == 3:
        return img.rot90(3, [2, 3])
    elif mode == 4:
        return img.rot90(2, [2, 3]).flip([2])
    elif mode == 5:
        return img.rot90(1, [2, 3])
    elif mode == 6:
        return img.rot90(2, [2, 3])
    elif mode == 7:
        return img.rot90(3, [2, 3]).flip([2])


class RB(nn.Module):
    def __init__(self, nf, bias, kz=3):
        super(RB, self).__init__()

        self.body = nn.Sequential(
            nn.Conv2d(nf, nf, kz, padding=kz // 2, bias=bias),
            nn.ReLU(inplace=True),
            nn.Conv2d(nf, nf, kz, padding=kz // 2, bias=bias),
        )

    def forward(self, x):

        return x + self.body(x)


class P_Weak(nn.Module):
    def __init__(self, in_nf, out_nf):
        super(P_Weak, self).__init__()

        bias, block, nb, scale_factor = False, RB, 2, 2

        mid_nf = [16, 32, 64, 128]

        conv = lambda in_nf, out_nf: nn.Conv2d(in_nf, out_nf, 3, padding=1, bias=bias)
        up = lambda nf, scale_factor: nn.ConvTranspose2d(
            nf, nf, scale_factor, stride=scale_factor, bias=bias
        )
        down = lambda nf, scale_factor: nn.Conv2d(
            nf, nf, scale_factor, stride=scale_factor, bias=bias
        )

        self.down1 = nn.Sequential(
            conv(in_nf, mid_nf[0]),
            *[block(mid_nf[0], bias) for _ in range(nb)],
            down(mid_nf[0], scale_factor),
        )
        self.down2 = nn.Sequential(
            conv(mid_nf[0], mid_nf[1]),
            *[block(mid_nf[1], bias) for _ in range(nb)],
            down(mid_nf[1], scale_factor),
        )
        self.down3 = nn.Sequential(
            conv(mid_nf[1], mid_nf[2]),
            *[block(mid_nf[2], bias) for _ in range(nb)],
            down(mid_nf[2], scale_factor),
        )

        self.body = nn.Sequential(
            conv(mid_nf[2], mid_nf[3]),
            *[block(mid_nf[3], bias) for _ in range(nb)],
            conv(mid_nf[3], mid_nf[2]),
        )

        self.up3 = nn.Sequential(
            up(mid_nf[2], scale_factor),
            *[block(mid_nf[2], bias) for _ in range(nb)],
            conv(mid_nf[2], mid_nf[1]),
        )
        self.up2 = nn.Sequential(
            up(mid_nf[1], scale_factor),
            *[block(mid_nf[1], bias) for _ in range(nb)],
            conv(mid_nf[1], mid_nf[0]),
        )
        self.up1 = nn.Sequential(
            up(mid_nf[0], scale_factor),
            *[block(mid_nf[0], bias) for _ in range(nb)],
            conv(mid_nf[0], out_nf),
        )

    def forward(self, x):

        x1 = self.down1(x)
        x2 = self.down2(x1)
        x3 = self.down3(x2)

        x = self.body(x3)

        x = self.up3(x + x3)
        x = self.up2(x + x2)
        x = self.up1(x + x1)
        return x


class P_Strong(nn.Module):
    def __init__(self, in_nf, out_nf):
        super(P_Strong, self).__init__()
        bias, block, nb, scale_factor = False, RB, 4, 2
        mid_nf = [32, 64, 128, 256]
        conv = lambda in_c, out_c, kz=3: nn.Conv2d(
            in_c, out_c, kz, padding=kz // 2, bias=bias
        )
        conv1x1 = lambda in_c, out_c: nn.Conv2d(in_c, out_c, 1, bias=bias)
        up = lambda nf, scale: nn.ConvTranspose2d(
            nf, nf, scale, stride=scale, bias=bias
        )
        down = lambda nf, scale: nn.Conv2d(nf, nf, scale, stride=scale, bias=bias)
        self.down1 = nn.Sequential(
            conv(in_nf, mid_nf[0]),
            *[block(mid_nf[0], bias) for _ in range(nb)],
            down(mid_nf[0], scale_factor),
        )
        self.down2 = nn.Sequential(
            conv(mid_nf[0], mid_nf[1]),
            *[block(mid_nf[1], bias) for _ in range(nb)],
            down(mid_nf[1], scale_factor),
        )
        self.down3 = nn.Sequential(
            conv(mid_nf[1], mid_nf[2]),
            *[block(mid_nf[2], bias) for _ in range(nb)],
            down(mid_nf[2], scale_factor),
        )

        body_blocks = [
            conv1x1(mid_nf[2], mid_nf[3]),
            nn.ReLU(inplace=True),
            conv(mid_nf[3], mid_nf[3]),
            nn.ReLU(inplace=True),
            conv1x1(mid_nf[3], mid_nf[2]),
            nn.ReLU(inplace=True),
        ]
        body_blocks.extend([block(mid_nf[2], bias) for _ in range(nb + 1)])
        self.body = nn.Sequential(*body_blocks)

        self.up3 = nn.Sequential(
            up(mid_nf[2], scale_factor),
            *[block(mid_nf[2], bias) for _ in range(nb)],
            conv(mid_nf[2], mid_nf[1]),
        )
        self.up2 = nn.Sequential(
            up(mid_nf[1], scale_factor),
            *[block(mid_nf[1], bias) for _ in range(nb)],
            conv(mid_nf[1], mid_nf[0]),
        )
        self.up1 = nn.Sequential(
            up(mid_nf[0], scale_factor),
            *[block(mid_nf[0], bias) for _ in range(nb)],
            conv(mid_nf[0], out_nf),
        )

    def forward(self, x):
        x1 = self.down1(x)
        x2 = self.down2(x1)
        x3 = self.down3(x2)
        x_body = self.body(x3)
        x = self.up3(x_body + x3)
        x = self.up2(x + x2)
        x = self.up1(x + x1)
        return x


class Phase(nn.Module):
    def __init__(
        self, img_nf, B, P_module, key_dim=128, embed_dim=16, m_map_channels=0
    ):
        super(Phase, self).__init__()

        bias, nf, nb, onf = True, 8, 3, 3
        self.rho = nn.Parameter(torch.Tensor([0.5]))
        self.key_embed = None

        p_input_channels = img_nf + onf + m_map_channels

        if key_dim > 0:
            self.key_embed = nn.Sequential(
                nn.Linear(key_dim, embed_dim), nn.ReLU(inplace=True)
            )
            p_input_channels += embed_dim

        self.P = P_module(p_input_channels, img_nf)
        self.B = B

        self.E = nn.Sequential(
            nn.Conv2d(1, nf, 1, bias=bias),
            *[RB(nf, bias, kz=1) for _ in range(nb)],
            nn.Conv2d(nf, onf, 1, bias=bias),
        )

    def forward(
        self, x, cs_ratio_map, PhiT_Phi, PhiT_y, mode, shape_info, key=None, m_map=None
    ):

        b, c, h, w = shape_info
        l = (h // self.B) * (w // self.B)
        N = self.B * self.B

        x = x - self.rho * (torch.bmm(PhiT_Phi, x) - PhiT_y)

        x_reshaped = x.view(b, l, N, c).permute(0, 3, 2, 1).reshape(b, c * N, l)
        x = F.fold(x_reshaped, (h, w), self.B, stride=self.B)

        x_rotated = H(x, mode)
        cs_ratio_map_rotated = H(cs_ratio_map, mode)
        saliency_feature = self.E(cs_ratio_map_rotated)

        features_to_concat = [x_rotated, saliency_feature]
        if m_map is not None:
            features_to_concat.append(H(m_map, mode))

        if key is not None and self.key_embed is not None:
            key_embedding = self.key_embed(key)

            key_map = key_embedding.view(b, -1, 1, 1).expand(-1, -1, h, w)

            rotated_key_map = H(key_map, mode)

            features_to_concat.append(rotated_key_map)

        concat_features = torch.cat(features_to_concat, dim=1)

        x_rotated = x_rotated + self.P(concat_features)
        return H(x_rotated, mode, inv=True)


def batch_correct_torch(Q, target_sum, N, max_iter=20):

    Q = torch.clamp(Q, 0, N).round()

    for _ in range(max_iter):
        delta = Q.sum(dim=1) - target_sum
        if delta.abs().sum() < 1:
            break
        Q -= (delta / Q.shape[1]).unsqueeze(1)
        Q = torch.clamp(Q, 0, N).round()

    final_delta = (Q.sum(dim=1) - round(target_sum)).long()
    for i in range(Q.shape[0]):
        d = final_delta[i]
        if d > 0:
            valid_indices = (Q[i] > 0).nonzero().squeeze(-1)
            if len(valid_indices) > 0:
                correction_indices = valid_indices[
                    torch.randperm(len(valid_indices))[:d]
                ]
                Q[i, correction_indices] -= 1
        elif d < 0:
            d = -d
            valid_indices = (Q[i] < N).nonzero().squeeze(-1)
            if len(valid_indices) > 0:
                correction_indices = valid_indices[
                    torch.randperm(len(valid_indices))[:d]
                ]
                Q[i, correction_indices] += 1
    return Q.round()


class MPP_DCSNet(nn.Module):
    def __init__(self, phase_num, B, img_nf, Phi_init, key_dim=128):
        super().__init__()

        self.phase_num = phase_num
        self.B, self.N = B, B**2

        self.Phi = nn.Parameter(Phi_init.reshape(self.N, self.N))

        self.key2shift = nn.Sequential(
            nn.Linear(key_dim, 64), nn.ReLU(), nn.Linear(64, img_nf), nn.Sigmoid()
        )

        self.RS_A = nn.ModuleList(
            [
                Phase(img_nf=img_nf, B=B, P_module=P_Weak, key_dim=0)
                for _ in range(phase_num)
            ]
        )
        self.RS_B = nn.ModuleList(
            [
                Phase(
                    img_nf=img_nf,
                    B=B,
                    P_module=P_Strong,
                    key_dim=key_dim,
                    m_map_channels=img_nf,
                )
                for _ in range(phase_num)
            ]
        )

        self.index_mask = torch.arange(1, self.N + 1)

    def forward(self, image_batch, mask_batch, key_tensors, modes, r_avg):
        b, c, h, w = image_batch.shape
        l = (h // self.B) * (w // self.B)
        L = b * l

        image_batch_centered = image_batch - 0.5

        mask_unfold = F.unfold(mask_batch, self.B, stride=self.B)
        block_scores = torch.mean(mask_unfold, 1)

        T_low = 0.2

        T_high = 0.6
        w_j = torch.clamp((block_scores - T_low) / (T_high - T_low), min=0, max=1)

        is_private = (block_scores > T_low).float().view(L, 1, 1)

        s_shift_vals = self.key2shift(key_tensors)

        key_seed = int(key_tensors.sum()) & ((1 << 63) - 1)

        g_generator = torch.Generator(device=key_tensors.device).manual_seed(
            key_seed + 1
        )
        mu_g = 0.0

        sigma_g = 0.8

        g_raw = torch.normal(
            mean=mu_g,
            std=sigma_g,
            size=(L, self.N, c),
            generator=g_generator,
            device=key_tensors.device,
        )

        with torch.no_grad():
            channel_std = torch.std(image_batch, dim=1, keepdim=True).mean(
                dim=[2, 3], keepdim=True
            )
            is_gray_mask = channel_std < 1e-2
            is_gray_mask_expanded = is_gray_mask.repeat_interleave(l, dim=0).view(
                L, 1, 1
            )

        g_gray = g_raw[:, :, 0:1].repeat(1, 1, c)

        m = torch.where(is_gray_mask_expanded, g_gray, g_raw)

        m_reshaped = m.view(b, l, self.N, c)
        m_for_fold = m_reshaped.permute(0, 3, 2, 1).reshape(b, c * self.N, l)
        m_map = F.fold(m_for_fold, (h, w), self.B, stride=self.B)

        overall_privacy_ratio = mask_batch.mean()
        r_base, r_max = (0.3, 0.5) if overall_privacy_ratio > 0.3 else (0.2, 0.4)
        block_rates = (r_base + w_j * (r_max - r_base)).reshape(b, l)
        target_sum = r_avg * l * self.N
        Q_unfold = batch_correct_torch(block_rates * self.N, target_sum, self.N)
        q_stack = Q_unfold.reshape(-1, 1).repeat(1, self.N)
        row_mask = F.relu(q_stack - self.index_mask.to(q_stack.device) + 1.0).sign()
        cs_ratio_map = F.interpolate(
            (Q_unfold / self.N).view(b, 1, h // self.B, w // self.B),
            scale_factor=self.B,
            mode="nearest",
        )

        block_stack = (
            F.unfold(image_batch_centered, self.B, stride=self.B)
            .view(b, c, self.N, l)
            .permute(0, 3, 2, 1)
            .reshape(L, self.N, c)
        )
        s_rep_channel = s_shift_vals.repeat_interleave(l, dim=0).view(L, 1, c)
        s_applied = s_rep_channel * is_private
        block_stack_shifted = block_stack + s_applied

        additive_perturbation = torch.where(is_private.bool(), m, torch.zeros_like(m))
        perturbed_block_stack = block_stack_shifted + additive_perturbation

        Phi_stack = self.Phi.unsqueeze(0).expand(L, -1, -1)
        Phi_stack_masked = Phi_stack * row_mask.unsqueeze(2)
        y = Phi_stack_masked.matmul(perturbed_block_stack)

        Phi_t_stack = self.Phi.t().unsqueeze(0).expand(L, -1, -1)
        PhiT_y = torch.bmm(Phi_t_stack, y)
        PhiT_Phi = torch.bmm(Phi_t_stack, Phi_stack_masked)

        x_A, x_B = PhiT_y, PhiT_y
        shape_info_multi_channel = [b, c, h, w]
        for j in range(self.phase_num):
            x_A = self.RS_A[j](
                x_A, cs_ratio_map, PhiT_Phi, PhiT_y, modes[j], shape_info_multi_channel
            )
            x_B = self.RS_B[j](
                x_B,
                cs_ratio_map,
                PhiT_Phi,
                PhiT_y,
                modes[j],
                shape_info_multi_channel,
                key=key_tensors,
                m_map=m_map,
            )

            if j < self.phase_num - 1:
                x_A = (
                    F.unfold(x_A, self.B, stride=self.B)
                    .view(b, c, self.N, l)
                    .permute(0, 3, 2, 1)
                    .reshape(L, self.N, c)
                )
                x_B = (
                    F.unfold(x_B, self.B, stride=self.B)
                    .view(b, c, self.N, l)
                    .permute(0, 3, 2, 1)
                    .reshape(L, self.N, c)
                )

        x_rec_A = torch.clamp(x_A + 0.5, 0, 1)
        x_rec_B = torch.clamp(x_B + 0.5, 0, 1)

        with torch.no_grad():
            is_gray_mask_for_output = is_gray_mask.view(b, 1, 1, 1)

        x_rec_A_gray = torch.mean(x_rec_A, dim=1, keepdim=True).repeat(1, c, 1, 1)
        x_rec_A = torch.where(is_gray_mask_for_output, x_rec_A_gray, x_rec_A)

        x_rec_B_gray = torch.mean(x_rec_B, dim=1, keepdim=True).repeat(1, c, 1, 1)
        x_rec_B = torch.where(is_gray_mask_for_output, x_rec_B_gray, x_rec_B)

        perturbed_image_centered = F.fold(
            perturbed_block_stack.reshape(b, l, self.N, c)
            .permute(0, 3, 2, 1)
            .reshape(b, c * self.N, l),
            (h, w),
            self.B,
            stride=self.B,
        )
        perturbed_image = torch.clamp(perturbed_image_centered + 0.5, 0, 1)

        return x_rec_A, x_rec_B, w_j.flatten(), Q_unfold, perturbed_image.detach(), m
