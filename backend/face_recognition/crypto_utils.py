"""Pure-stdlib authenticated symmetric encryption for biometric embeddings.

Implements Encrypt-then-MAC using only Python standard library primitives:
- Random 16-byte IV (`secrets.token_bytes`)
- SHA-256 CTR-mode keystream (`hashlib.sha256`)
- 32-byte HMAC-SHA256 authentication tag (`hmac.new` + `hmac.compare_digest`)

Compatible with 32-byte URL-safe base64 keys (such as Fernet keys in `.env`).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import secrets

_IV_SIZE = 16
_TAG_SIZE = 32
_KEY_SIZE = 32
_MIN_TOKEN_SIZE = _IV_SIZE + _TAG_SIZE


class InvalidBiometricToken(ValueError):
    """Raised when ciphertext fails format checks or HMAC authentication."""


def _derive_subkeys(key_b64: str) -> tuple[bytes, bytes]:
    """Decode a 32-byte URL-safe base64 key and derive independent enc/MAC subkeys."""
    if not isinstance(key_b64, str) or not key_b64.strip():
        raise ValueError("BIOMETRIC_ENCRYPTION_KEY is empty or not a string")

    try:
        master_key = base64.urlsafe_b64decode(key_b64.strip().encode("ascii"))
    except (binascii.Error, UnicodeEncodeError) as exc:
        raise ValueError(f"BIOMETRIC_ENCRYPTION_KEY is not valid base64: {exc}") from exc

    if len(master_key) != _KEY_SIZE:
        raise ValueError(
            f"BIOMETRIC_ENCRYPTION_KEY must decode to {_KEY_SIZE} bytes, got {len(master_key)}"
        )

    enc_key = hmac.new(master_key, b"proxate-sha256-ctr-enc-v1", hashlib.sha256).digest()
    mac_key = hmac.new(master_key, b"proxate-hmac-sha256-mac-v1", hashlib.sha256).digest()
    return enc_key, mac_key


def validate_key(key_b64: str) -> None:
    """Validate that `key_b64` is a well-formed 32-byte URL-safe base64 key."""
    _derive_subkeys(key_b64)


def _generate_keystream(enc_key: bytes, iv: bytes, length: int) -> bytes:
    """Generate `length` bytes of SHA-256 CTR-mode keystream."""
    if length == 0:
        return b""

    blocks = bytearray()
    counter = 0
    while len(blocks) < length:
        counter_bytes = counter.to_bytes(8, "big")
        blocks.extend(hashlib.sha256(enc_key + iv + counter_bytes).digest())
        counter += 1
    return bytes(blocks[:length])


def _xor_bytes(data: bytes, keystream: bytes) -> bytes:
    """XOR `data` with `keystream` of identical length."""
    return bytes(a ^ b for a, b in zip(data, keystream))


def encrypt_bytes(data: bytes, key_b64: str) -> bytes:
    """Encrypt and authenticate `data` using a 32-byte base64 key.

    Token layout: ``iv (16 bytes) || ciphertext (N bytes) || hmac_tag (32 bytes)``.
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("data must be bytes-like")

    plaintext = bytes(data)
    enc_key, mac_key = _derive_subkeys(key_b64)
    iv = secrets.token_bytes(_IV_SIZE)

    keystream = _generate_keystream(enc_key, iv, len(plaintext))
    ciphertext = _xor_bytes(plaintext, keystream)
    tag = hmac.new(mac_key, iv + ciphertext, hashlib.sha256).digest()
    return iv + ciphertext + tag


def decrypt_bytes(token: bytes, key_b64: str) -> bytes:
    """Verify HMAC-SHA256 tag and decrypt a token produced by `encrypt_bytes`."""
    if not isinstance(token, (bytes, bytearray, memoryview)):
        raise TypeError("token must be bytes-like")

    raw = bytes(token)
    if len(raw) < _MIN_TOKEN_SIZE:
        raise InvalidBiometricToken("Encrypted token is truncated or malformed")

    enc_key, mac_key = _derive_subkeys(key_b64)
    iv = raw[:_IV_SIZE]
    ciphertext = raw[_IV_SIZE:-_TAG_SIZE]
    tag = raw[-_TAG_SIZE:]

    expected_tag = hmac.new(mac_key, iv + ciphertext, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected_tag):
        raise InvalidBiometricToken("Authentication tag verification failed")

    keystream = _generate_keystream(enc_key, iv, len(ciphertext))
    return _xor_bytes(ciphertext, keystream)
