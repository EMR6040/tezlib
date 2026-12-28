"""Dondurulmuş veri setlerini Drive'dan yükler. Test içeriği ekrana basılmaz."""
import json
import os

from .config import D


def load_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_dev():
    return load_jsonl(os.path.join(D, "dev_set.jsonl"))


def load_test():
    """Test kayıtlarını yükler. Yalnızca sayıyı yazdırır, içeriğe bakmayın."""
    t = load_jsonl(os.path.join(D, "test_set.jsonl"))
    print("test kayıt sayısı:", len(t))
    return t


def test_blocks(test):
    """İlk 100 kayıt birincil blok, sonraki 100 önceden ilan edilmiş tekrar (replikasyon) bloğu."""
    return test[:100], test[100:200]
