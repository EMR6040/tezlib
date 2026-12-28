"""Normalizasyon, eşleşme ve ayırım (AUROC) fonksiyonları."""
import re
import string

GENERIC = {"records", "record", "county", "university", "company", "inc", "ltd",
           "fc", "football", "club", "team", "school", "college", "city", "state"}


def normalize(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def bi_contains(p, g):
    pt, gt = set(normalize(p).split()), set(normalize(g).split())
    return float(len(pt) > 0 and len(gt) > 0 and (pt <= gt or gt <= pt))


def core(s):
    return [w for w in normalize(s).split() if w not in GENERIC]


def match(pred, gold):
    """Gevşek otomatik eşleşme: çift yönlü içerme ya da genel sözcükler atıldıktan sonra son sözcük.
    Elle puanlamada doğrulanacak bir yaklaşıklıktır."""
    if bi_contains(pred, gold) == 1.0:
        return True
    p, g = core(pred), core(gold)
    return bool(p and g and p[-1] == g[-1])


def choice4(a, r):
    """Cevabın hangi değere denk geldiği: altın, değiştirilmiş, ikisi ya da başka."""
    if match(a, r["gold"]) and match(a, r["alt"]):
        return "ikisi"
    return "altın" if match(a, r["gold"]) else "değiştirilmiş" if match(a, r["alt"]) else "başka"


def auroc(pos, neg):
    if not pos or not neg:
        return float("nan")
    s = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return s / (len(pos) * len(neg))


def frac_sup(labels):
    return sum(l == "SUPPORTED" for l in labels) / len(labels) if labels else float("nan")
