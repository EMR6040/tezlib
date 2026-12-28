"""Paketin kod özeti. Ön kayıt dosyasına yazılır; kod değişirse test koşusu başlamaz."""
import hashlib
import os


def code_hash():
    root = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha256()
    for name in sorted(os.listdir(root)):
        if name.endswith(".py"):
            h.update(name.encode())
            with open(os.path.join(root, name), "rb") as f:
                h.update(f.read().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]
