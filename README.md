# MPP-DCSNet

MPP-DCSNet implements the method described in *MPP-DCSNet: A Multi-Level
Privacy-Preserving Deep Compressed Sensing Network*. This repository contains
the model, the training script, and a reconstruction example for User A and
User B. The example also supports the optional fixed-length transport mode.

## 1. Install

Open a terminal in the repository root. Use Python 3.9 in a dedicated environment.

    python -m venv .venv

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or
`source .venv/bin/activate` in a Unix shell. Install the inference dependencies.

    python -m pip install -r requirements.txt

For training, install the additional dependencies.

    python -m pip install -r requirements-train.txt

The test runs on CPU by default. A CUDA build of PyTorch supports GPU training
and testing with `--device cuda`.

## 2. Run the included test

    python -m mpp_dcsnet.test --output outputs/test

The test uses `examples/2_test.png` and creates a rectangular ROI without an
external mask. The zero-based upper-left and lower-right coordinates are
`(128, 128)` and `(223, 223)`, both inclusive. The default sampling rate is
0.3, and the measurement budget uses a reference area of 512 by 512 pixels.
The test pads the image to full sensing blocks and crops each reconstruction
to the original dimensions.

This command uses an untrained model to check that the pipeline runs. The
output directory contains four PNGs.

- `input.png` is the input image.
- `roi.png` is the binary ROI mask.
- `user_a.png` is the reconstruction from the public measurements.
- `user_b.png` is the reconstruction from the public measurements and matching key context.

Use a new output directory for each run.

## 3. Download and test the pretrained checkpoint

The pretrained checkpoint is distributed separately. The Baidu Netdisk
download link will be added here when the share is available.

Place `net_params.pkl` in `mpp_dcsnet/model/`. Create the directory if needed.
The file is a PyTorch state dictionary for the default architecture with
32-by-32 sensing blocks and 11 unfolding stages.

Verify the file against the SHA-256 digest below. In Windows PowerShell, run
`Get-FileHash mpp_dcsnet/model/net_params.pkl -Algorithm SHA256`. On Linux,
run `sha256sum mpp_dcsnet/model/net_params.pkl`.

    fff8151b2338a2ff6c8f42033c3afb340458191813fab621e56e124d93865925

Run the test from the repository root.

    python -m mpp_dcsnet.test --checkpoint mpp_dcsnet/model/net_params.pkl --sampling-rate 0.3 --output outputs/test_trained

Add `--device cuda` if CUDA is available. The same four PNG files are saved
in `outputs/test_trained/`. Each run uses a fresh key and nonce.

## 4. Try fixed-length transport

The optional transport module implements packet format `MPPPAD02`. To run
the included image through authenticated transport before reconstruction:

    python -m mpp_dcsnet.test --fixed-length-transport --output outputs/test_padded

The test generates a separate transport key in memory, reports the packet
size, and reconstructs from the measurements recovered by the receiver.
To run the transport example with pretrained weights:

    python -m mpp_dcsnet.test --checkpoint mpp_dcsnet/model/net_params.pkl --fixed-length-transport --output outputs/test_padded_trained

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

Put 128-by-128 PNG image patches in `data/train_images/` and grayscale ROI
masks of the same size and with matching filenames in `data/train_masks/`.
Use white for pixels inside the ROI and black elsewhere. For example, pair
`data/train_images/0001.png` with `data/train_masks/0001.png`. Supply the
training images and masks separately.

    python -m mpp_dcsnet.train --image-dir data/train_images --mask-dir data/train_masks --model_dir outputs/model --log_dir outputs/train_log

Checkpoints are saved under `outputs/model/` and the log is written under
`outputs/train_log/`. Run `python -m mpp_dcsnet.train --help` to set the
training schedule and checkpoint interval.

To test a checkpoint you trained, point `--checkpoint` at that file.

    python -m mpp_dcsnet.test --checkpoint path/to/your_checkpoint.pkl --sampling-rate 0.3 --output outputs/test_own_checkpoint

Set `--phase-num` and `--block-size` to the values used during training if
you changed the architecture.

## Files

- `mpp_dcsnet/__init__.py` marks the Python package.
- `mpp_dcsnet/model.py` defines the network and measurement allocation.
- `mpp_dcsnet/train.py` trains the network and writes checkpoints.
- `mpp_dcsnet/deployment.py` samples images and reconstructs them for both users.
- `mpp_dcsnet/keying.py` derives the inputs for keyed sampling and reconstruction.
- `mpp_dcsnet/test.py` runs the fixed-image test.
- `mpp_dcsnet/transport_v2.py` encodes and decodes authenticated block records.
- `examples/2_test.png` is a prepared copy of [Kodak image 17](https://r0k.us/graphics/kodak/kodim17.html), photographed by Stephen Wolf.
