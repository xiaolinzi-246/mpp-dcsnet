"""Train the original MPP-DCSNet reconstruction network."""

import glob
import os
import random
import secrets
from argparse import ArgumentParser
from time import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from .model import MPP_DCSNet


class MyDataset(Dataset):
    def __init__(self, image_dir, mask_dir):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.image_files = sorted(os.listdir(image_dir))
        self.transform = transforms.ToTensor()

    def __getitem__(self, index):

        image_name = self.image_files[index]
        image_path, mask_path = (
            os.path.join(self.image_dir, image_name),
            os.path.join(self.mask_dir, image_name),
        )

        image_cv = cv2.imdecode(
            np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED
        )
        if image_cv is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        if image_cv.ndim == 2:
            image_cv = cv2.cvtColor(image_cv, cv2.COLOR_GRAY2RGB)
        elif image_cv.shape[2] == 1:
            image_cv = cv2.cvtColor(image_cv, cv2.COLOR_GRAY2RGB)
        elif image_cv.shape[2] == 4:
            image_cv = cv2.cvtColor(image_cv, cv2.COLOR_BGRA2RGB)
        elif image_cv.shape[2] == 3:
            image_cv = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)

        mask_cv = cv2.imdecode(
            np.fromfile(mask_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE
        )

        image_tensor = self.transform(image_cv)
        mask_tensor = (self.transform(mask_cv) > 0.5).float()

        return image_tensor, mask_tensor

    def __len__(self):
        return len(self.image_files)


def main():
    parser = ArgumentParser(
        description="Multi-level Privacy-Preserving CS Network Training"
    )
    parser.add_argument(
        "--start_epoch", type=int, default=0, help="Epoch to resume from."
    )
    parser.add_argument(
        "--end_epoch", type=int, default=480, help="Final training epoch."
    )
    parser.add_argument(
        "--learning_rate", type=float, default=1e-5, help="Adam learning rate."
    )
    parser.add_argument(
        "--phase_num", type=int, default=11, help="Number of reconstruction phases."
    )
    parser.add_argument(
        "--block_size", type=int, default=32, help="Sensing block size."
    )
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size.")
    parser.add_argument(
        "--num_workers", type=int, default=8, help="Number of data loader workers."
    )
    parser.add_argument(
        "--gpu_list", type=str, default="0", help="Comma-separated CUDA device indices."
    )
    parser.add_argument(
        "--alpha", type=float, default=1.2, help="User A non-ROI loss weight."
    )
    parser.add_argument(
        "--beta", type=float, default=7.5, help="User B non-ROI loss weight."
    )
    parser.add_argument(
        "--gamma", type=float, default=0.05, help="User A ROI loss weight."
    )
    parser.add_argument(
        "--delta", type=float, default=6.0, help="User B ROI loss weight."
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default="model",
        help="Directory for model checkpoints.",
    )
    parser.add_argument(
        "--log_dir", type=str, default="log", help="Directory for training logs."
    )
    parser.add_argument(
        "--image-dir",
        required=True,
        help="Directory of 128 by 128 PNG training patches.",
    )
    parser.add_argument(
        "--mask-dir", required=True, help="Directory of matching ROI masks."
    )
    parser.add_argument(
        "--save_interval", type=int, default=40, help="Checkpoint interval in epochs."
    )

    args = parser.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_list
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print("CUDA is running")
    else:
        print("CPU is running")

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

    seed = 0
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    patch_size = 128
    N = args.block_size**2
    key_dim = 128
    key_generator = torch.Generator(device=device)

    IMAGE_DIR_PATH = args.image_dir
    MASK_DIR_PATH = args.mask_dir
    train_set = MyDataset(image_dir=IMAGE_DIR_PATH, mask_dir=MASK_DIR_PATH)
    my_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        pin_memory=True,
    )

    print("Initializing the sensing matrix...")
    image_files = sorted(glob.glob(os.path.join(IMAGE_DIR_PATH, "*.png")))
    if not image_files:
        raise FileNotFoundError(f"No training images in {IMAGE_DIR_PATH}.")

    training_patches = [
        cv2.imdecode(np.fromfile(file, dtype=np.uint8), cv2.IMREAD_GRAYSCALE) / 255.0
        for file in image_files
    ]
    training_tensor = torch.from_numpy(np.array(training_patches)).float().unsqueeze(1)
    patch_num = training_tensor.shape[0]
    d = patch_size // args.block_size
    l = (patch_size // args.block_size) ** 2

    x = (
        training_tensor.view(patch_num, 1, d, args.block_size, d, args.block_size)
        .permute(0, 1, 3, 5, 2, 4)
        .reshape(patch_num, 1 * N, l)
        .permute(0, 2, 1)
        .reshape(patch_num * l, 1 * N)
    )

    x_eig_values, x_eig_vectors = torch.linalg.eig(x.t().mm(x))
    sorted_indices = x_eig_values.real.sort(descending=True)[1]
    Phi_init = x_eig_vectors.real.t()[sorted_indices]
    Phi_init = F.normalize(Phi_init, p=2, dim=0)
    print("Sensing matrix initialization finished.")

    model = MPP_DCSNet(args.phase_num, args.block_size, 3, Phi_init, key_dim).to(device)

    if "," in args.gpu_list and torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs!")

        model = torch.nn.DataParallel(model)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.2, patience=5, verbose=True
    )
    scaler = GradScaler()

    run_name = f"MPP_DCSNet_layer_{args.phase_num}_block_{args.block_size}_ADAPTIVE"
    model_dir = os.path.join(args.model_dir, run_name)
    if args.start_epoch > 0:
        filename = f"net_params_{args.start_epoch}.pkl"
        model_path = os.path.join(model_dir, filename)
        if not os.path.isfile(model_path):
            prior_run_name = run_name.replace("_DCSNet_", "_CSNet_", 1)
            prior_path = os.path.join(args.model_dir, prior_run_name, filename)
            if os.path.isfile(prior_path):
                model_path = prior_path
        if os.path.exists(model_path):
            print(f"Resuming training by loading weights from {model_path}")
            model.load_state_dict(
                torch.load(model_path, map_location=device, weights_only=True),
                strict=False,
            )
        else:
            print(
                f"Warning: Checkpoint file not found at {model_path}. Starting from scratch."
            )

    log_path = os.path.join(args.log_dir, f"{run_name}.txt")
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    print("Start Multi-level Privacy-Preserving CS Network training...")

    for epoch_i in range(args.start_epoch + 1, args.end_epoch + 1):
        start_time = time()
        epoch_loss = 0.0
        epoch_loss_a_non_priv = 0.0
        epoch_loss_a_priv = 0.0

        epoch_loss_b_non_priv = 0.0
        epoch_loss_b_priv = 0.0

        epoch_psnr_a_non_priv = 0.0
        epoch_psnr_a_priv = 0.0

        epoch_psnr_b_non_priv = 0.0
        epoch_psnr_b_priv = 0.0

        progress_bar = tqdm(my_loader, desc=f"Epoch {epoch_i}/{args.end_epoch}")
        for batch_idx, (image_batch, mask_batch) in enumerate(progress_bar):
            image_batch, mask_batch = image_batch.to(device), mask_batch.to(device)
            b, c, h, w = image_batch.shape

            key_tensors = torch.zeros(b, key_dim, device=device)
            for i in range(b):
                key_generator.manual_seed(secrets.randbits(64))
                key_tensors[i] = torch.randn(
                    key_dim, generator=key_generator, device=device
                )

            rand_modes = [random.randint(0, 7) for _ in range(args.phase_num)]

            q = random.randint(1, N)

            r_avg = q / N

            optimizer.zero_grad()

            with autocast(dtype=torch.float16):
                x_rec_A, x_rec_B, w_j_flat, _, perturbed_image, m_from_model = model(
                    image_batch, mask_batch, key_tensors, rand_modes, r_avg
                )

                with torch.no_grad():
                    unfold_params = {
                        "kernel_size": args.block_size,
                        "stride": args.block_size,
                    }

                    image_unfold = F.unfold(image_batch, **unfold_params)

                    non_private_mask_pixel = 1.0 - mask_batch

                    private_mask_pixel = mask_batch

                    mask_non_PIXEL = F.unfold(
                        non_private_mask_pixel.expand(-1, c, -1, -1), **unfold_params
                    )
                    mask_priv_PIXEL = F.unfold(
                        private_mask_pixel.expand(-1, c, -1, -1), **unfold_params
                    )

                    w_j_reshaped = w_j_flat.view(b, -1)

                    is_non_private = (w_j_reshaped == 0).float()
                    mask_non_BLOCK = (
                        is_non_private.view(b, -1, 1)
                        .expand(-1, -1, c * N)
                        .permute(0, 2, 1)
                    )

                    is_private = (w_j_reshaped > 0).float()
                    mask_priv_BLOCK = (
                        is_private.view(b, -1, 1).expand(-1, -1, c * N).permute(0, 2, 1)
                    )

                x_rec_A_unfold = F.unfold(x_rec_A, **unfold_params)

                x_rec_B_unfold = F.unfold(x_rec_B, **unfold_params)

                final_mask_A_non = mask_non_BLOCK * mask_non_PIXEL

                num_non_private_pixels = final_mask_A_non.sum()

                loss_A_non_sum = (
                    (
                        x_rec_A_unfold * final_mask_A_non
                        - image_unfold * final_mask_A_non
                    )
                    .pow(2)
                    .sum()
                )
                loss_A_non_priv = (
                    loss_A_non_sum / num_non_private_pixels
                    if num_non_private_pixels > 0
                    else torch.tensor(0.0).to(device)
                )

                with torch.no_grad():
                    m_fold_input = (
                        m_from_model.view(b, l, N, c)
                        .permute(0, 3, 2, 1)
                        .reshape(b, c * N, l)
                    )
                    target_m_image_centered = F.fold(
                        m_fold_input,
                        (h, w),
                        kernel_size=args.block_size,
                        stride=args.block_size,
                    )

                    target_noise_image = torch.clamp(
                        target_m_image_centered + 0.5, 0, 1
                    )

                    target_noise_unfold = F.unfold(target_noise_image, **unfold_params)

                final_mask_A_priv = mask_priv_BLOCK * mask_priv_PIXEL

                num_private_pixels = final_mask_A_priv.sum()

                loss_A_priv_sum = (
                    (
                        x_rec_A_unfold * final_mask_A_priv
                        - target_noise_unfold * final_mask_A_priv
                    )
                    .pow(2)
                    .sum()
                )
                loss_A_priv = (
                    loss_A_priv_sum / num_private_pixels
                    if num_private_pixels > 0
                    else torch.tensor(0.0).to(device)
                )

                num_pixels_B_non = mask_non_BLOCK.sum()
                loss_B_non_sum = (
                    (x_rec_B_unfold * mask_non_BLOCK - image_unfold * mask_non_BLOCK)
                    .pow(2)
                    .sum()
                )
                loss_B_non_priv = (
                    loss_B_non_sum / num_pixels_B_non
                    if num_pixels_B_non > 0
                    else torch.tensor(0.0).to(device)
                )

                num_pixels_B_priv = mask_priv_BLOCK.sum()
                loss_B_priv_sum = (
                    (x_rec_B_unfold * mask_priv_BLOCK - image_unfold * mask_priv_BLOCK)
                    .pow(2)
                    .sum()
                )
                loss_B_priv = (
                    loss_B_priv_sum / num_pixels_B_priv
                    if num_pixels_B_priv > 0
                    else torch.tensor(0.0).to(device)
                )

                reconstruction_loss = (
                    args.beta * loss_B_non_priv
                    + args.delta * loss_B_priv
                    + args.alpha * loss_A_non_priv
                    + args.gamma * loss_A_priv
                )
                total_loss = reconstruction_loss

            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += total_loss.item()
            epoch_loss_a_non_priv += loss_A_non_priv.item()
            epoch_loss_a_priv += loss_A_priv.item()

            epoch_loss_b_non_priv += loss_B_non_priv.item()
            epoch_loss_b_priv += loss_B_priv.item()

            with torch.no_grad():
                d_h = h // args.block_size
                d_w = w // args.block_size

                w_j_decision = w_j_flat.view(b, d_h, d_w)

                is_non_priv_block = (w_j_decision == 0).float()
                is_priv_block = (w_j_decision > 0).float()

                mask_non_block_pixel = (
                    is_non_priv_block.repeat_interleave(args.block_size, dim=1)
                    .repeat_interleave(args.block_size, dim=2)
                    .unsqueeze(1)
                )

                mask_priv_block_pixel = (
                    is_priv_block.repeat_interleave(args.block_size, dim=1)
                    .repeat_interleave(args.block_size, dim=2)
                    .unsqueeze(1)
                )

                num_pixels_non = torch.sum(mask_non_block_pixel)
                num_pixels_priv = torch.sum(mask_priv_block_pixel)

                if num_pixels_non > 0:
                    mse_a_non = (
                        F.mse_loss(
                            x_rec_A * mask_non_block_pixel,
                            image_batch * mask_non_block_pixel,
                            reduction="sum",
                        )
                        / num_pixels_non
                    )
                    psnr_a_non_priv = 10 * torch.log10(1.0 / mse_a_non)
                else:
                    psnr_a_non_priv = torch.tensor(0.0).to(device)

                if num_pixels_priv > 0:
                    mse_a_priv = (
                        F.mse_loss(
                            x_rec_A * mask_priv_block_pixel,
                            image_batch * mask_priv_block_pixel,
                            reduction="sum",
                        )
                        / num_pixels_priv
                    )
                    psnr_a_priv = 10 * torch.log10(1.0 / mse_a_priv)
                else:
                    psnr_a_priv = torch.tensor(0.0).to(device)

                epoch_psnr_a_non_priv += psnr_a_non_priv.item()
                epoch_psnr_a_priv += psnr_a_priv.item()

                if num_pixels_non > 0:
                    mse_b_non = (
                        F.mse_loss(
                            x_rec_B * mask_non_block_pixel,
                            image_batch * mask_non_block_pixel,
                            reduction="sum",
                        )
                        / num_pixels_non
                    )
                    psnr_b_non_priv = 10 * torch.log10(1.0 / mse_b_non)
                else:
                    psnr_b_non_priv = torch.tensor(0.0).to(device)

                if num_pixels_priv > 0:
                    mse_b_priv = (
                        F.mse_loss(
                            x_rec_B * mask_priv_block_pixel,
                            image_batch * mask_priv_block_pixel,
                            reduction="sum",
                        )
                        / num_pixels_priv
                    )
                    psnr_b_priv = 10 * torch.log10(1.0 / mse_b_priv)
                else:
                    psnr_b_priv = torch.tensor(0.0).to(device)

                epoch_psnr_b_non_priv += psnr_b_non_priv.item()
                epoch_psnr_b_priv += psnr_b_priv.item()

                if (batch_idx + 1) % 50 == 0:
                    current_psnr_a_non_priv = psnr_a_non_priv.item()
                    current_psnr_a_priv = psnr_a_priv.item()

                    current_psnr_b_non_priv = psnr_b_non_priv.item()
                    current_psnr_b_priv = psnr_b_priv.item()

                    is_private_flat = (w_j_flat > 0).float()
                    c1 = is_private_flat.sum().item()
                    total_blocks = is_private_flat.numel()
                    c0 = total_blocks - c1
                    ratios_str = (
                        f"[{c0 / total_blocks:.2f}, {c1 / total_blocks:.2f}]"
                        if total_blocks > 0
                        else "[0,0]"
                    )

                    log_str = (
                        f">> batch {batch_idx + 1}: loss={total_loss.item():.3f}, "
                        f"PSNR_A(Non-P)={current_psnr_a_non_priv:.2f}dB, PSNR_A(Priv)={current_psnr_a_priv:.2f}dB, "
                        f"PSNR_B(Non-P)={current_psnr_b_non_priv:.2f}dB, PSNR_B(Priv)={current_psnr_b_priv:.2f}dB, "
                        f"ratios={ratios_str}, r_avg={r_avg:.3f}"
                    )

                    m_samples = m_from_model[0, 0, :].tolist()
                    m_mean = m_from_model.mean().item()
                    m_std = m_from_model.std().item()
                    m_min = m_from_model.min().item()
                    m_max = m_from_model.max().item()
                    log_str += f", m_stats(/mean/std/min/max): {m_mean:.4f}/{m_std:.4f}/{m_min:.4f}/{m_max:.4f}"
                    log_str += f", m_samples: [{m_samples[0]:.4f}, {m_samples[1]:.4f}, {m_samples[2]:.4f}]"
                    print(log_str)

        avg_epoch_loss_for_scheduler = epoch_loss / len(my_loader)

        avg_psnr_a_non_priv = epoch_psnr_a_non_priv / len(my_loader)
        avg_psnr_a_priv = epoch_psnr_a_priv / len(my_loader)

        avg_psnr_b_non_priv = epoch_psnr_b_non_priv / len(my_loader)
        avg_psnr_b_priv = epoch_psnr_b_priv / len(my_loader)

        scheduler.step(avg_epoch_loss_for_scheduler)

        log_data = (
            f"[{epoch_i}/{args.end_epoch}] Avg Loss: {avg_epoch_loss_for_scheduler:.4f} "
            f"(L_A_non: {epoch_loss_a_non_priv / len(my_loader):.4f}, "
            f"L_A_priv: {epoch_loss_a_priv / len(my_loader):.4f}, "
            f"L_B(non): {epoch_loss_b_non_priv / len(my_loader):.4f}, "
            f"L_B(priv): {epoch_loss_b_priv / len(my_loader):.4f}) | "
            f"Avg PSNR_A(Non-P): {avg_psnr_a_non_priv:.2f}dB, PSNR_A(Priv): {avg_psnr_a_priv:.2f}dB, "
            f"Avg PSNR_B(Non-P): {avg_psnr_b_non_priv:.2f}dB, PSNR_B(Priv): {avg_psnr_b_priv:.2f}dB, "
            f"Time: {time() - start_time:.2f}s"
        )
        print(log_data)

        with open(log_path, "a") as f:
            f.write(log_data + "\n")

        if epoch_i % args.save_interval == 0:
            torch.save(model.state_dict(), f"{model_dir}/net_params_{epoch_i}.pkl")


if __name__ == "__main__":
    main()
