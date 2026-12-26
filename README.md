# MPP-DCSNet

MPP-DCSNet implements the method described in *MPP-DCSNet: A Multi-Level
Privacy-Preserving Deep Compressed Sensing Network*. This repository contains
the model, the training script, and a reconstruction example for User A and
User B. The example also supports the optional fixed-length transport mode.

## 1. Install

Run all commands from the repository root, which contains both
`examples/` and `mpp-dcsnet/`. Use Python 3.9 in a dedicated environment.

If your local copy uses `mpp_dcsnet/`, replace `mpp-dcsnet` with `mpp_dcsnet`
in the module names and paths below.

    python -m venv .venv

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or
`source .venv/bin/activate` in a Unix shell. Install the inference dependencies.

    python -m pip install -r requirements.txt

## 2. Run reconstruction with pretrained weights

Download `net_params.pkl` using the [Baidu Netdisk link and extraction code](mpp-dcsnet/model/net-params.txt).
Save the file as `mpp-dcsnet/model/net_params.pkl`. The checkpoint contains
the PyTorch state dictionary for 32 × 32 sensing blocks and 11 unfolding stages.

Verify the SHA-256 digest before loading the checkpoint.

- PowerShell: `Get-FileHash mpp-dcsnet/model/net_params.pkl -Algorithm SHA256`
- Linux: `sha256sum mpp-dcsnet/model/net_params.pkl`

    fff8151b2338a2ff6c8f42033c3afb340458191813fab621e56e124d93865925

Run the example on CPU. Add `--device cuda` to use a CUDA-enabled PyTorch installation.
Choose a new output directory for each run.

    python -m mpp-dcsnet.test --checkpoint mpp-dcsnet/model/net_params.pkl --sampling-rate 0.3 --output outputs/test_trained

The script reads `examples/2_test.png` and marks a 96 × 96 ROI from
`(128, 128)` to `(223, 223)` in zero-based coordinates, including both endpoints.
At SR = 0.3, the measurement budget uses a reference area of 512 × 512 pixels.
The script pads the image to complete sensing blocks and crops the outputs to
the original dimensions. Each run uses a fresh key and nonce.

The output directory contains four PNG files.

- `input.png` is the original image.
- `roi.png` is the binary ROI mask.
- `user_a.png` is the semi-authorized reconstruction from the public measurements.
- `user_b.png` is the fully authorized reconstruction with the matching key context.

## 3. Optional smoke test without pretrained weights

    python -m mpp-dcsnet.test --output outputs/smoke

This check uses randomly initialized network parameters and an identity
sensing matrix to verify that the pipeline runs and writes the four output files.
Use the pretrained checkpoint in Section 2 to assess reconstruction quality.

## 4. Try fixed-length transport

Run the pretrained model with authenticated transport and fixed-length padding.

    python -m mpp-dcsnet.test --checkpoint mpp-dcsnet/model/net_params.pkl --fixed-length-transport --output outputs/test_padded_trained

The script generates a separate transport key in memory, reports the packet
size, and reconstructs from the measurements recovered by the receiver.

This format uses 32-by-32 blocks, 11 unfolding stages, and one image with
three channels per packet.

The module uses the Advanced Encryption Standard in Galois/Counter Mode
(AES-GCM) to protect each block record, including its measurement count.
The padded format gives all block records in an image the same length using
capacity determined by the public sampling configuration. The receiver
recovers the original counts and measurements before reconstruction.
The transport key and the User B reconstruction key are separate. Provision
the transport key to the sender and authorized receivers when using the
module outside the in-process test.

For an authenticated comparison without padding, call
`transport_v2.encode(packet, transport_key, padded=False)`. The encoder
returns the serialized packet and the record sizes in bytes. Both formats
use `transport_v2.decode(wire, transport_key)` to recover the packet.

## 5. Train

We trained MPP-DCSNet on 12,800 face-centered patches cropped from WIDER FACE.
See the [training data description](mpp-dcsnet/data/data_train.txt) for the
input format. The prepared patches and masks are currently withheld during peer review.

Install the training dependencies.

    python -m pip install -r requirements-train.txt

For training with your own data, place 128 × 128 PNG patches in
`data/train_images/` and the corresponding grayscale ROI masks in
`data/train_masks/` at the repository root. Match filenames exactly.
For example, pair `data/train_images/0001.png` with `data/train_masks/0001.png`.
Use white for sensitive pixels and black for the background.

The training script initializes the sensing matrix from all training patches.
Use the full training set for this step. A handful of example patches can
produce an unstable initialization and nonfinite losses. To reduce GPU memory
use, adjust `--batch_size` while keeping the full dataset in place.

    python -m mpp-dcsnet.train --image-dir data/train_images --mask-dir data/train_masks --model_dir outputs/model --log_dir outputs/train_log

Checkpoints are saved under `outputs/model/` and the log is written under
`outputs/train_log/`. Run `python -m mpp-dcsnet.train --help` to set the
training schedule and checkpoint interval.

To test a checkpoint you trained, point `--checkpoint` at that file.

    python -m mpp-dcsnet.test --checkpoint path/to/your_checkpoint.pkl --sampling-rate 0.3 --output outputs/test_own_checkpoint

Set `--phase-num` and `--block-size` to the values used during training if
you changed the architecture.

## Files

- `mpp-dcsnet/model.py` defines the network and measurement allocation.
- `mpp-dcsnet/train.py` trains the network and writes checkpoints.
- `mpp-dcsnet/deployment.py` handles sampling and reconstruction for both users.
- `mpp-dcsnet/keying.py` derives the inputs for keyed sampling and reconstruction.
- `mpp-dcsnet/test.py` runs the fixed-image example.
- `mpp-dcsnet/transport_v2.py` encodes and decodes authenticated block records.
- `mpp-dcsnet/model/net-params.txt` contains the pretrained checkpoint download instructions.
- `mpp-dcsnet/data/data_train.txt` describes the training data.
- `examples/2_test.png` is a prepared copy of [Kodak image 17](https://r0k.us/graphics/kodak/kodim17.html), photographed by Stephen Wolf.
