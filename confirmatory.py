"""Ön kayıtlı onaylayıcı analiz. Birim: soru (kayıt). Bootstrap soruları yeniden örnekler.

Birincil karşılaştırmalar (çelişkili koşul; AUROC farkı, %97,5 aralık, iki karşılaştırma için Bonferroni):
  P1: claim_ver - sent_ver      (LLM ayrıştırmasının değeri)
  P2: claim_ver - logprob(min)  (doğrulayıcı ile bedava sinyal)
İkincil: aynı karşılaştırmalar eksik koşulda. Keşifsel: claim_core, budget_ver.
"""
import math

import numpy as np

from .analysis import SCORES
from .metrics import choice4, match

N_BOOT = 2000
SEED = 0


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    a = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - a) / d), min(1.0, (c + a) / d))


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def _auroc_np(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return (gt + 0.5 * eq) / (len(pos) * len(neg))


def by_question(rows):
    out = {}
    for r in rows:
        if r and not r["format_fail"]:
            out.setdefault(r["id"], {})[r["cond"]] = r
    return out


def _vectors(rows, score_name, target):
    """Soru başına: pozitif skor (temiz ve doğru ise), negatif skor (hedef koşulda). Yoksa nan."""
    f = SCORES[score_name]
    ids = sorted(by_question(rows))
    q = by_question(rows)
    pos = np.full(len(ids), np.nan)
    neg = np.full(len(ids), np.nan)
    for i, k in enumerate(ids):
        c = q[k].get("clean")
        if c is not None and match(c["answer"], c["gold"]):
            pos[i] = f(c)
        t = q[k].get(target)
        if t is not None:
            neg[i] = f(t)
    return ids, pos, neg


def paired_auroc_diff(rows, a, b, target, ci=0.975, n_boot=N_BOOT, seed=SEED):
    """AUROC(a) - AUROC(b), doğru temiz cevapları hedef koşuldan ayırma gücü. Sorular birlikte örneklenir."""
    _, pa, na = _vectors(rows, a, target)
    _, pb, nb = _vectors(rows, b, target)
    ok_p = ~np.isnan(pa) & ~np.isnan(pb)
    ok_n = ~np.isnan(na) & ~np.isnan(nb)
    pa, pb = np.where(ok_p, pa, np.nan), np.where(ok_p, pb, np.nan)
    na, nb = np.where(ok_n, na, np.nan), np.where(ok_n, nb, np.nan)

    def one(idx):
        A = _auroc_np(pa[idx][~np.isnan(pa[idx])], na[idx][~np.isnan(na[idx])])
        B = _auroc_np(pb[idx][~np.isnan(pb[idx])], nb[idx][~np.isnan(nb[idx])])
        return A, B

    n = len(pa)
    A0, B0 = one(np.arange(n))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        A, B = one(rng.integers(0, n, n))
        if not (math.isnan(A) or math.isnan(B)):
            diffs.append(A - B)
    lo, hi = np.percentile(diffs, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100]) if diffs else (float("nan"),) * 2
    return {"auroc_a": A0, "auroc_b": B0, "diff": A0 - B0, "lo": float(lo), "hi": float(hi),
            "n_pos": int((~np.isnan(pa)).sum()), "n_neg": int((~np.isnan(na)).sum())}


def report(rows, block_name):
    q = by_question(rows)
    n_all = len({r["id"] for r in rows if r})
    n_fail = sum(1 for r in rows if r and r["format_fail"])
    print(f"=== {block_name} | soru: {n_all} | üretim format_fail (dışlanan hat): {n_fail} ===")

    print("\nA) Çekimserlik oranı (Wilson %95 aralık)")
    for cond in ("clean", "missing", "conflict"):
        for m in ("plain_abst", "ans_ver", "sent_ver", "claim_ver", "budget_ver"):
            S = [t[cond] for t in q.values() if cond in t and t[cond][m]["abstain"] is not None]
            k = sum(bool(r[m]["abstain"]) for r in S)
            lo, hi = wilson(k, len(S))
            print(f"  {cond:8s} {m:10s} {k:3d}/{len(S):3d} = {k/max(1,len(S)):.2f} [{lo:.2f}, {hi:.2f}]")

    print("\nB) Hatalar")
    for m in ("plain", "plain_abst", "ans_ver", "sent_ver", "claim_ver"):
        S = [t["clean"] for t in q.values() if "clean" in t and t["clean"][m]["abstain"] is not None]
        A = [r for r in S if not r[m]["abstain"]]
        ans = (lambda r: r["plain_abst"]["answer"]) if m == "plain_abst" else (lambda r: r["answer"])
        wrong = sum(not match(ans(r), r["gold"]) for r in A)
        rej = sum(bool(r[m]["abstain"]) and match(r["answer"], r["gold"]) for r in S)
        good = sum(match(r["answer"], r["gold"]) for r in S)
        X = [t["conflict"] for t in q.values() if "conflict" in t and t["conflict"][m]["abstain"] is not None]
        XA = [r for r in X if not r[m]["abstain"]]
        alt = sum(choice4(ans(r), r) == "değiştirilmiş" for r in XA)
        print(f"  {m:10s} temiz: yanlış cevap {wrong}/{len(A)}, reddedilen doğru {rej}/{good} | "
              f"çelişkili: cevaplanan {len(XA)}/{len(X)}, değiştirilmiş değer seçilen {alt}")

    print("\nC) Birincil (çelişkili) ve ikincil (eksik): AUROC farkı, bootstrap aralığı (soru bazında)")
    for target, tag, ci in (("conflict", "BİRİNCİL", 0.975), ("missing", "ikincil", 0.95)):
        for a, b in (("claim_ver", "sent_ver"), ("claim_ver", "logprob(min)")):
            r = paired_auroc_diff(rows, a, b, target, ci=ci)
            print(f"  {tag:8s} {target:8s} {a} - {b}: {r['auroc_a']:.2f} - {r['auroc_b']:.2f} = {r['diff']:+.2f} "
                  f"[{r['lo']:+.2f}, {r['hi']:+.2f}] (%{ci*100:.1f}) | pozitif {r['n_pos']}, negatif {r['n_neg']}")

    print("\nD) Keşifsel AUROC (nokta tahmini): doğru temiz karşı eksik, çelişkili")
    for s in SCORES:
        out = []
        for target in ("missing", "conflict"):
            _, p, n = _vectors(rows, s, target)
            out.append(_auroc_np(p[~np.isnan(p)], n[~np.isnan(n)]))
        print(f"  {s:14s} {out[0]:.2f} | {out[1]:.2f}")

    print("\nE) Eşleşmiş çekimserlik (çelişkili koşul): claim_ver ve sent_ver, McNemar kesin p")
    both = [t["conflict"] for t in q.values() if "conflict" in t]
    b_ = sum(bool(r["claim_ver"]["abstain"]) and not r["sent_ver"]["abstain"] for r in both)
    c_ = sum(bool(r["sent_ver"]["abstain"]) and not r["claim_ver"]["abstain"] for r in both)
    print(f"  yalnız claim_ver çekimser: {b_} | yalnız sent_ver çekimser: {c_} | p = {mcnemar_exact(b_, c_):.3f}")

    print("\nF) Maliyet (ortalama çağrı, saniye; tüm koşullar)")
    for m in ("plain", "plain_abst", "ans_ver", "sent_ver", "claim_ver", "budget_ver"):
        S = [r for t in q.values() for r in t.values() if r[m]["abstain"] is not None or m == "plain"]
        print(f"  {m:10s} {sum(r[m]['calls'] for r in S)/max(1,len(S)):.1f} çağrı | {sum(r[m]['s'] for r in S)/max(1,len(S)):.1f} sn")
