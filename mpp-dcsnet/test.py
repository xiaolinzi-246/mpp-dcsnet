"""Reconstruct the bundled test image for User A and User B."""

import argparse
import random
from pathlib import Path
from secrets import token_bytes

import cv2
import numpy as np
import torch

from .deployment import KeyedDeploy
from .keying import new_master_key, new_nonce, public_packet
from .transport_v2 import decode, encode

DEFAULT_BLOCK_SIZE = 32
DEFAULT_PHASE_COUNT = 11
IMAGE_PATH = Path(__file__).resolve().parents[1] / "examples" / "2_test.png"
ROI = (128, 128, 223, 223)
REFERENCE_AREA = 512**2
SAMPLING_SEED = 2028


def load_models(checkpoint, device, phase_count, block_size):
    torch.manual_seed(2026)
    measurements = block_size**2
    sensing = (
        torch.eye(measurements)
        if checkpoint is None
        else torch.zeros(measurements, measurements)
    )
    keyed = KeyedDeploy(phase_count, block_size, 3, sensing)
    if checkpoint is not None:
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        keyed.load_state_dict(
            {name.removeprefix("module."): value for name, value in weights.items()}
        )
    unkeyed = KeyedDeploy(phase_count, block_size, 3, sensing)
    unkeyed.load_state_dict(keyed.state_dict())
    return keyed.to(device).eval(), unkeyed.to(device).eval()


def read_image(path):
    if not path.is_file():
        raise ValueError(f"File not found: {path}")
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def write_png(path, pixels):
    ok, encoded = cv2.imencode(".png", pixels)
    if not ok:
        raise OSError(f"Could not encode {path}")
    encoded.tofile(path)


@torch.inference_mode()
def reconstruct(
    rgb,
    roi,
    output,
    device,
    checkpoint,
    rate=0.3,
    phase_count=DEFAULT_PHASE_COUNT,
    block_size=DEFAULT_BLOCK_SIZE,
    fixed_length_transport=False,
):
    if fixed_length_transport and (block_size, phase_count) != (
        DEFAULT_BLOCK_SIZE, DEFAULT_PHASE_COUNT
    ):
        raise ValueError("Fixed-length transport requires 32x32 blocks and 11 phases.")
    height, width = rgb.shape[:2]
    if roi.shape != (height, width):
        raise ValueError(
            "The input image and ROI mask must have the same width and height."
        )
    target = int(rate * REFERENCE_AREA + 0.5)
    if target < 1:
        raise ValueError(
            "The sampling rate must allocate at least one measurement per channel."
        )

    padding = ((0, (-height) % block_size), (0, (-width) % block_size))
    padded_rgb = np.pad(rgb, (*padding, (0, 0)))
    binary_roi = roi > 127
    padded_roi = np.pad(binary_roi, padding)
    image = (
        torch.from_numpy(padded_rgb / 255.0).float().permute(2, 0, 1)[None].to(device)
    )
    mask = torch.from_numpy(padded_roi)[None, None].to(device, dtype=torch.float32)

    keyed, unkeyed = load_models(checkpoint, device, phase_count, block_size)
    if target > padded_roi.size:
        raise ValueError("The measurement budget exceeds the padded image capacity.")
    rng = random.Random(SAMPLING_SEED)
    modes = [rng.randint(0, 7) for _ in range(phase_count)]
    keyed.bind_master_key(new_master_key(), new_nonce())
    torch.manual_seed(SAMPLING_SEED)
    packet = public_packet(keyed.client_sampling(image, mask, target / padded_roi.size))
    if packet["y"].numel() != rgb.shape[2] * target:
        raise RuntimeError(
            "The allocator did not produce the requested measurement count."
        )

    if fixed_length_transport:
        packet["rand_modes"] = modes
        transport_key = token_bytes(32)
        wire, record_sizes = encode(packet, transport_key)
        packet = decode(wire, transport_key, device=device)
        modes = packet["rand_modes"]
        print(f"Authenticated packet: {len(wire):,} bytes, {len(record_sizes)} block records.")

    reconstructions = {}
    for user, model in (("A", unkeyed), ("B", keyed)):
        reconstruction, _ = model.server_reconstruction(packet, user, modes)
        cropped = reconstruction[0, :, :height, :width]
        if not torch.isfinite(cropped).all().item():
            raise ValueError(
                f"User {user} reconstruction contains nonfinite values. Check the checkpoint."
            )
        pixels = cropped.permute(1, 2, 0).cpu().numpy()
        reconstructions[user] = (pixels.clip(0, 1) * 255).astype(np.uint8)

    output.mkdir(parents=True, exist_ok=False)
    write_png(output / "input.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    write_png(output / "roi.png", binary_roi.astype(np.uint8) * 255)
    for user, pixels in reconstructions.items():
        write_png(
            output / f"user_{user.lower()}.png", cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
        )
    print(f"Saved input, ROI, and both reconstructions to {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help=(
            "Path to a trusted MPP-DCSNet state dictionary. "
            "Use mpp_dcsnet/model/net_params.pkl for the provided checkpoint. "
            "Uses an untrained model if omitted."
        ),
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory."
    )
    parser.add_argument("--sampling-rate", type=float, default=0.3)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--phase-num", type=int, default=DEFAULT_PHASE_COUNT)
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE)
    parser.add_argument(
        "--fixed-length-transport",
        action="store_true",
        help="Use the optional authenticated transport with equal-length block records.",
    )
    args = parser.parse_args()
    if not 0 < args.sampling_rate <= 1:
        parser.error("--sampling-rate must be greater than zero and at most one")
    if args.phase_num < 1 or args.block_size < 1:
        parser.error("--phase-num and --block-size must be positive")
    if args.output.exists():
        parser.error("--output must be a new directory")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.set_num_threads(2)
    try:
        bgr = read_image(IMAGE_PATH)
        height, width = bgr.shape[:2]
        x0, y0, x1, y1 = ROI
        if x1 >= width or y1 >= height:
            raise ValueError("The fixed ROI lies outside the test image.")
        roi = np.zeros((height, width), dtype=np.uint8)
        roi[y0 : y1 + 1, x0 : x1 + 1] = 255
        reconstruct(
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
            roi,
            args.output,
            torch.device(args.device),
            args.checkpoint,
            args.sampling_rate,
            args.phase_num,
            args.block_size,
            fixed_length_transport=args.fixed_length_transport,
        )
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
