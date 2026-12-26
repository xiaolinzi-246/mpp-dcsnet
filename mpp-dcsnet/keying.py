"""Key derivation for image sampling and reconstruction.

Keeps the 128-dimensional Logistic conditioning interface. Texture noise is
derived separately from the full binary master secret, without a short PRNG seed.
"""

import secrets
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

# The protocol identifier also serves as the HKDF domain separation label.
PREFIX = bytes.fromhex(
    "4d50502d4443534e65742d6d61737465723132382d484b44462d4145534354522d7631"
)
SCHEME = PREFIX.decode("ascii")


def new_master_key():
    """16 random bytes: a nominal binary master-key domain of size 2**128."""
    return secrets.token_bytes(16)


def new_nonce():
    """Public per-image context. Do not reuse with a master key for another image."""
    return secrets.token_bytes(16)


def _validate(master_key, nonce):
    if not isinstance(master_key, bytes) or len(master_key) != 16:
        raise ValueError("The master key must be exactly 16 bytes")
    if not isinstance(nonce, bytes) or len(nonce) != 16:
        raise ValueError("The public nonce must be exactly 16 bytes")


def _subkey(master_key, nonce, purpose):
    _validate(master_key, nonce)
    return HKDF(
        algorithm=hashes.SHA256(), length=16, salt=nonce, info=PREFIX + b"/" + purpose
    ).derive(master_key)


def _stream(key, count):
    # Zero initial counter is scoped to the distinct HKDF-derived key for this
    # master/nonce/purpose. Context uniqueness is the caller's responsibility.
    if count < 0 or count > 2**32:
        raise ValueError("Invalid single-image stream length")
    encryptor = Cipher(algorithms.AES(key), modes.CTR(bytes(16))).encryptor()
    return encryptor.update(bytes(count)) + encryptor.finalize()


def _normal_samples(key, count, sigma):
    """Fixed float64 Box-Muller mapping, converted to float32 once."""
    pairs = (count + 1) // 2
    words = np.frombuffer(_stream(key, pairs * 16), dtype=">u8") >> np.uint64(11)
    uniform = (words.astype(np.float64) + 0.5) * (2.0**-53)
    uniform = np.clip(uniform, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0)).reshape(
        -1, 2
    )
    radius = np.sqrt(-2.0 * np.log(uniform[:, 0]))
    angle = 2.0 * np.pi * uniform[:, 1]
    result = np.empty(pairs * 2, np.float64)
    result[0::2] = radius * np.cos(angle)
    result[1::2] = radius * np.sin(angle)
    return (result[:count] * sigma).astype(np.float32)


@dataclass(frozen=True)
class KeyContext:
    master_key: bytes = field(repr=False)
    nonce: bytes

    def __post_init__(self):
        _validate(self.master_key, self.nonce)

    def vector(self, device="cpu"):
        # Preserve the native Logistic conditioning-vector construction and ranges.
        # Texture generation uses a separate derivation branch.
        raw = _stream(_subkey(self.master_key, self.nonce, b"conditioning"), 16)
        u0 = (int.from_bytes(raw[:8], "big") >> 11) * 2.0**-53
        u1 = (int.from_bytes(raw[8:], "big") >> 11) * 2.0**-53
        x, mu = 0.1 + 0.8 * u0, 3.57 + 0.43 * u1
        for _ in range(100):
            x = mu * x * (1.0 - x)
        sequence = []
        for _ in range(128):
            x = mu * x * (1.0 - x)
            sequence.append(x)
        # CPU normalization defines the reference conditioning vector.
        t = torch.tensor(sequence, dtype=torch.float32)
        return ((t - t.mean()) / (t.std() + 1e-6))[None].to(device)

    def noise(self, shape_info, is_gray_mask, block=32, device="cpu"):
        b, c, h, w = map(int, shape_info)
        if b != 1 or c != 3 or h % block or w % block:
            raise ValueError(
                "Keyed sampling requires one RGB image with block-aligned dimensions"
            )
        l, n = (h // block) * (w // block), block**2
        key = _subkey(self.master_key, self.nonce, b"texture")
        values = _normal_samples(key, l * n * c, 0.8).reshape(l, n, c)
        m = torch.from_numpy(values).to(device)
        if bool(is_gray_mask.reshape(-1)[0]):
            m = m[:, :, :1].repeat(1, 1, c)
        folded = m.view(1, l, n, c).permute(0, 3, 2, 1).reshape(1, c * n, l)
        return m, F.fold(folded, (h, w), block, stride=block)


def make_variant(BaseDeploy):
    """A deployment-only subclass; no extra trainable parameters or weight keys."""

    class KeyedDeploy(BaseDeploy):
        def bind_master_key(self, master_key, nonce):
            self._key_context = KeyContext(master_key, nonce)
            return self

        def _context(self):
            context = getattr(self, "_key_context", None)
            if context is None:
                raise ValueError("Bind the master key and per-image public nonce first")
            return context

        def generate_key(self, batch_size, device):
            if batch_size != 1:
                raise ValueError(
                    "One independent key/nonce context is required per image"
                )
            return self._context().vector(device)

        def generate_noise_map(self, key_tensors, shape_info, is_gray_mask, L):
            context = self._context()
            if not torch.equal(key_tensors, context.vector(key_tensors.device)):
                raise ValueError(
                    "Conditioning vector does not match the bound master/nonce context"
                )
            expected = (shape_info[2] // self.B) * (shape_info[3] // self.B)
            if int(L) != expected:
                raise ValueError("Block count mismatch")
            return context.noise(shape_info, is_gray_mask, self.B, key_tensors.device)

        def client_sampling(self, image_batch, mask_batch, r_avg):
            packet = super().client_sampling(image_batch, mask_batch, r_avg)
            packet["key_scheme"] = SCHEME
            packet["key_nonce"] = self._context().nonce
            return packet

        def server_reconstruction(self, pkg, user_type="A", rand_modes=None):
            if pkg.get("key_scheme") != SCHEME:
                raise ValueError("Packet is not from this keying scheme")
            packet = {k: v for k, v in pkg.items() if k != "key"}
            if user_type == "B":
                context = self._context()
                if packet.get("key_nonce") != context.nonce:
                    raise ValueError("Public nonce does not match the receiver context")
                packet["key"] = context.vector(packet["y"].device)
            return super().server_reconstruction(packet, user_type, rand_modes)

    return KeyedDeploy


def public_packet(packet):
    """The master key is never placed in a packet; remove the internal vector too."""
    return {key: value for key, value in packet.items() if key != "key"}
