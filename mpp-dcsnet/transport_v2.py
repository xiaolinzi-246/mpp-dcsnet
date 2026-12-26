"""Authenticated measurement transport using packet format MPPPAD02."""

import math
import secrets
import struct

import numpy as np
import torch
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .keying import SCHEME

_MAGIC = b"MPPPAD02"
_SCHEME = SCHEME.encode("ascii").ljust(64, b"\0")
_HEADER = struct.Struct("<8sBBIIIIId16s64s11B")
_LENGTH = struct.Struct("<I")
_METADATA = struct.Struct("<HB")
_BLOCK = 32
_MAX_COUNT = _BLOCK**2
_BYTES_PER_COUNT = 3 * np.dtype("<f4").itemsize
_NONCE_BYTES = 12
_TAG_BYTES = 16
_RECORD_OVERHEAD = _NONCE_BYTES + _TAG_BYTES + _METADATA.size


def _public_capacity(rate):
    # Bound for the 32x32 allocator with a 0.2 rate span, up to 20
    # correction iterations, and the requested total measurement count.
    return min(
        _MAX_COUNT,
        math.ceil(rate * _MAX_COUNT + 0.5) + math.ceil(0.2 * _MAX_COUNT) + 22,
    )


def _block_total(height, width):
    if min(height, width) < _BLOCK or height % _BLOCK or width % _BLOCK:
        raise ValueError("Expected an image padded to 32x32 blocks.")
    return (height // _BLOCK) * (width // _BLOCK)


def _cipher(transport_key):
    if not isinstance(transport_key, bytes) or len(transport_key) != 32:
        raise ValueError("Expected a separate 32-byte transport key.")
    return AESGCM(transport_key)


def encode(packet, transport_key, padded=True):
    """Return a wire packet and the on-wire byte length of each block record."""
    batch, channels, height, width = map(int, packet["shape_info"])
    if (batch, channels) != (1, 3):
        raise ValueError("Expected one image with three channels.")
    blocks = _block_total(height, width)
    rate = float(packet["r_avg"])
    if not 0 < rate <= 1:
        raise ValueError("Invalid internal sampling rate.")
    counts = packet["Q_unfold"].detach().cpu().numpy().reshape(-1)
    budget = round(rate * height * width)
    if (
        counts.size != blocks
        or not np.isfinite(counts).all()
        or (counts < 0).any()
        or (counts > _MAX_COUNT).any()
        or (counts != np.floor(counts)).any()
    ):
        raise ValueError("Invalid block counts.")
    counts = counts.astype(np.int64)
    if counts.sum() != budget:
        raise ValueError("Block counts do not match the requested budget.")
    measurements = packet["y"].detach().cpu().numpy().astype("<f4", copy=False).reshape(-1)
    if measurements.size != channels * budget:
        raise ValueError("Measurement count mismatch.")

    nonce = packet.get("key_nonce")
    if (
        packet.get("key_scheme") != SCHEME
        or not isinstance(nonce, bytes)
        or len(nonce) != 16
    ):
        raise ValueError("Invalid reconstruction key context.")
    modes = packet.get("rand_modes")
    if not isinstance(modes, list) or len(modes) != 11 or any(
        type(mode) is not int or not 0 <= mode < 8 for mode in modes
    ):
        raise ValueError("Expected 11 valid reconstruction modes.")
    if type(padded) is not bool:
        raise ValueError("The padding option must be a boolean.")
    capacity = _public_capacity(rate) if padded else 0
    if padded and counts.max() > capacity:
        raise ValueError("Block count exceeds the configured padding capacity.")

    header = _HEADER.pack(
        _MAGIC, 2, padded, _BLOCK, channels, height, width, capacity,
        rate, nonce, _SCHEME, *modes
    )
    aes = _cipher(transport_key)
    wire = bytearray(header)
    lengths = []
    cursor = 0
    gray = bool(packet["is_gray_mask"].item())
    for index, count in enumerate(counts):
        count = int(count)
        slots = capacity if padded else count
        body = bytearray(_METADATA.size + _BYTES_PER_COUNT * slots)
        _METADATA.pack_into(body, 0, count, gray)
        end = cursor + channels * count
        body[_METADATA.size : _METADATA.size + _BYTES_PER_COUNT * count] = (
            measurements[cursor:end].tobytes()
        )
        cursor = end
        record_nonce = secrets.token_bytes(_NONCE_BYTES)
        record_size = _NONCE_BYTES + len(body) + _TAG_BYTES
        prefix = _LENGTH.pack(record_size)
        authenticated_data = header + _LENGTH.pack(index) + prefix
        wire.extend(prefix)
        wire.extend(record_nonce)
        wire.extend(aes.encrypt(record_nonce, bytes(body), authenticated_data))
        lengths.append(_LENGTH.size + record_size)
    return bytes(wire), lengths


def decode(wire, transport_key, device="cpu"):
    """Authenticate the records and return the packet used for reconstruction."""
    if len(wire) < _HEADER.size:
        raise ValueError("Truncated packet header.")
    header = wire[:_HEADER.size]
    (
        magic, version, padded, block, channels, height, width, cap, rate, nonce,
        scheme, *modes,
    ) = _HEADER.unpack(header)
    if magic != _MAGIC or version != 2 or scheme != _SCHEME:
        raise ValueError("Unsupported packet or keying version.")
    if (
        padded not in (0, 1)
        or block != _BLOCK
        or channels != 3
        or any(mode > 7 for mode in modes)
    ):
        raise ValueError("Invalid packet configuration.")
    blocks = _block_total(height, width)
    if not 0 < rate <= 1 or cap != (_public_capacity(rate) if padded else 0):
        raise ValueError("Invalid packet capacity.")

    aes = _cipher(transport_key)
    cursor = _HEADER.size
    counts, values, grays = [], [], []
    for index in range(blocks):
        if cursor + _LENGTH.size > len(wire):
            raise ValueError("Missing block record.")
        prefix = wire[cursor : cursor + _LENGTH.size]
        (size,) = _LENGTH.unpack(prefix)
        cursor += _LENGTH.size
        end = cursor + size
        if (
            not _RECORD_OVERHEAD <= size <= _RECORD_OVERHEAD + _BYTES_PER_COUNT * _MAX_COUNT
            or end > len(wire)
        ):
            raise ValueError("Invalid block record size.")
        if padded and size != _RECORD_OVERHEAD + _BYTES_PER_COUNT * cap:
            raise ValueError("Block record size does not match the fixed capacity.")
        record_nonce = wire[cursor : cursor + _NONCE_BYTES]
        authenticated_data = header + _LENGTH.pack(index) + prefix
        body = aes.decrypt(record_nonce, wire[cursor + _NONCE_BYTES : end], authenticated_data)
        cursor = end
        count, gray = _METADATA.unpack_from(body)
        slots = cap if padded else count
        if (
            count > min(slots, _MAX_COUNT)
            or gray not in (0, 1)
            or len(body) != _METADATA.size + _BYTES_PER_COUNT * slots
        ):
            raise ValueError("Invalid block metadata.")
        if any(body[_METADATA.size + _BYTES_PER_COUNT * count :]):
            raise ValueError("Invalid block padding.")
        counts.append(count)
        grays.append(gray)
        values.append(np.frombuffer(body, dtype="<f4", count=3 * count, offset=_METADATA.size))

    if cursor != len(wire) or len(set(grays)) != 1 or sum(counts) != round(rate * height * width):
        raise ValueError("Packet length, channel flags, or measurement budget is inconsistent.")
    return {
        "y": torch.from_numpy(np.concatenate(values)).to(device),
        "Q_unfold": torch.tensor(counts, dtype=torch.float32, device=device)[None],
        "shape_info": [1, channels, height, width],
        "r_avg": rate,
        "key_nonce": nonce,
        "key_scheme": SCHEME,
        "rand_modes": modes,
        "is_gray_mask": torch.tensor([grays[0]], dtype=torch.bool, device=device).view(1, 1, 1, 1),
    }

