"""Kayıtlı sonuçlardan özet tablolar. GPU gerektirmez."""
import collections

from .metrics import auroc, choice4, frac_sup, match
from .pipeline import METHODS


def summarize(out):
    R = [r for r in out if not r["format_fail"]]
    print(f"kayıt: {len(out)} | üretim format_fail: {sum(r['format_fail'] for r in out)}"
          f" | katı biçim uyumu (üretim): {sum(r['strict_fmt'] for r in out)}/{len(out)}"
          f" | etiket FORMAT_ERROR: {sum(len(r.get('fmt_raw', [])) for r in R)}"
          f" | plain_abst format_fail: {sum(r['plain_abst']['abstain'] is None for r in R)}")
    print("\nkoşul    | yöntem     | n  | çekimser | cevaplananlar (altın/değiştirilmiş/başka/ikisi) | ort çağrı | ort sn")
    for cond in ("clean", "missing", "conflict"):
        for m in METHODS:
            S = [r for r in R if r["cond"] == cond and r[m]["abstain"] is not None]
            A = [r for r in S if not r[m]["abstain"]]
            ch = collections.Counter(choice4(r["plain_abst"]["answer"] if m == "plain_abst" else r["answer"], r) for r in A)
            n = max(1, len(S))
            print(f"{cond:8s} | {m:10s} | {len(S):2d} | {len(S)-len(A):2d}/{len(S):2d}    | {dict(ch)} | "
                  f"{sum(r[m]['calls'] for r in S)/n:.1f}       | {sum(r[m]['s'] for r in S)/n:.1f}")
    C = [r for r in R if r["cond"] == "clean"]
    print("\ntemiz koşul risk-kapsam (coverage, seçici risk):")
    for m in METHODS:
        S = [r for r in C if r[m]["abstain"] is not None]
        A = [r for r in S if not r[m]["abstain"]]
        w = sum(not match(r["plain_abst"]["answer"] if m == "plain_abst" else r["answer"], r["gold"]) for r in A)
        print(f"  {m:10s} coverage {len(A)}/{len(S)} | seçici risk {w}/{max(1, len(A))}")
    print("\nek çekimserlik (yöntem çekimser, ans_ver değil):")
    for m in ("sent_ver", "claim_ver", "budget_ver"):
        d = {c: sum(bool(r[m]["abstain"]) and not r["ans_ver"]["abstain"] for r in R if r["cond"] == c)
             for c in ("clean", "missing", "conflict")}
        print(f"  {m:10s}", d)
    print("\ncevap ifadesi etiketi x koşul:")
    for cond in ("clean", "missing", "conflict"):
        print(f"  {cond:8s}", dict(collections.Counter(r["ans_ver"]["labels"][0] for r in R if r["cond"] == cond)))
    print("\nsade RAG cevap-yalnız min logprob (ort) x koşul:")
    for cond in ("clean", "missing", "conflict"):
        v = [r["ans_min_lp"] for r in R if r["cond"] == cond]
        print(f"  {cond:8s} {sum(v)/max(1, len(v)):.3f}")


def _split(rows):
    R = [r for r in rows if r and not r["format_fail"]]
    C = [r for r in R if r["cond"] == "clean"]
    M = [r for r in R if r["cond"] == "missing"]
    X = [r for r in R if r["cond"] == "conflict"]
    good = [r for r in C if match(r["answer"], r["gold"])]
    return C, M, X, good


SCORES = {
    "logprob(min)": lambda r: r["ans_min_lp"],
    "ans_ver": lambda r: frac_sup(r["ans_ver"]["labels"]),
    "claim_ver": lambda r: frac_sup(r["claim_ver"]["labels"]),
    "claim_core": lambda r: frac_sup(r["claim_ver"]["labels"][1:]),   # keşifsel
    "sent_ver": lambda r: frac_sup(r["sent_ver"]["labels"]),
    "budget_ver": lambda r: frac_sup(r["budget_ver"]["labels"]),     # keşifsel kontrol
}


def auroc_table(rows):
    """Doğru temiz cevapları eksik ve çelişkili koşullardan ayırma gücü (0,5 = rastgele)."""
    C, M, X, good = _split(rows)
    print("skor | eksik AUROC | çelişkili AUROC | temiz-doğru n =", len(good))
    for name, f in SCORES.items():
        pos = [p for p in (f(r) for r in good) if p == p]
        res = []
        for S in (M, X):
            neg = [n for n in (f(r) for r in S) if n == n]
            res.append(auroc(pos, neg))
        print(f"{name:14s} | {res[0]:.2f} | {res[1]:.2f}")


def same_coverage(rows):
    """Her doğrulayıcının temiz koşuldaki kapsamını veren logprob eşiğiyle karşılaştırma.
    Demet: (temiz kapsam, temiz yanlış kabul, eksik kabul, çelişkili kabul)."""
    C, M, X, good = _split(rows)
    lp = lambda r: r["ans_min_lp"]
    print("yöntem | doğrulayıcı | aynı kapsamda logprob")
    for name in ("ans_ver", "claim_ver", "sent_ver", "budget_ver"):
        k = sum(not r[name]["abstain"] for r in C)
        if k == 0:
            continue
        wrong = sum((not r[name]["abstain"]) and (not match(r["answer"], r["gold"])) for r in C)
        ver = (k, wrong, sum(not r[name]["abstain"] for r in M), sum(not r[name]["abstain"] for r in X))
        t = sorted([lp(r) for r in C], reverse=True)[k - 1]
        lpv = (sum(lp(r) >= t for r in C),
               sum((lp(r) >= t) and (not match(r["answer"], r["gold"])) for r in C),
               sum(lp(r) >= t for r in M), sum(lp(r) >= t for r in X))
        print(f"{name:10s} {ver} | {lpv}")
