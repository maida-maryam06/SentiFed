"""
Supports Module 4 (Secure weight transfer).
Symmetric (Fernet/AES) encryption of serialized model weights, plus a
payload-size helper used by Module 7 to measure communication overhead.
"""
import os
import pickle
from cryptography.fernet import Fernet
from config import FERNET_KEY_PATH


def _get_or_create_key() -> bytes:
    if os.path.exists(FERNET_KEY_PATH):
        with open(FERNET_KEY_PATH, "rb") as f:
            return f.read()
    key = Fernet.generate_key()
    with open(FERNET_KEY_PATH, "wb") as f:
        f.write(key)
    return key


_fernet = Fernet(_get_or_create_key())


def encrypt_weights(parameters: list) -> bytes:
    """Function: Secure weight transfer (encrypt before sending over the wire)."""
    payload = pickle.dumps(parameters)
    return _fernet.encrypt(payload)


def decrypt_weights(token: bytes) -> list:
    payload = _fernet.decrypt(token)
    return pickle.loads(payload)


def payload_size_bytes(parameters: list) -> int:
    """Used by Module 7 to measure communication overhead per round."""
    return len(pickle.dumps(parameters))
