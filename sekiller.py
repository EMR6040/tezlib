#!/usr/bin/env python3
"""Rapordaki Şekil 1-5'i ham çıktılardan üretir (GPU gerekmez).

Kullanım:  python sekiller.py KOD_KLASORU VERI_KLASORU [--cikti fig]
  KOD_KLASORU: tezlib paketini içeren klasör; VERI_KLASORU: test_set.jsonl ve pipeline4_test_block*.jsonl
"""
import argparse, collections, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("kod"); ap.add_argument("veri"); ap.add_argument("--cikti", default="fig")
a = ap.parse_args(); OUT = Path(a.cikti); OUT.mkdir(exist_ok=True); sys.path.insert(0, a.kod)
from tezlib.analysis import SCORES
from tezlib.confirmatory import paired_auroc_diff, wilson, _auroc_np
from tezlib.metrics import match

oku = lambda ad: [json.loads(s) for s in open(Path(a.veri) / ad, encoding="utf-8") if s.strip()]
TEST = oku("test_set.jsonl")
BLOK = [oku(f"pipeline4_test_block{i}_afe180f4.jsonl") for i in (1, 2)]

plt.rcParams.update({"font.family": ["Carlito", "DejaVu Sans"], "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "legend.frameon": False})
RENK = ["#1f4e79", "#c55a11", "#548235", "#7f6000", "#7030a0"]; ISARET = ["o", "s", "^", "D", "v"]
virgul = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
def kaydet(fig, ad): fig.savefig(OUT / f"{ad}.png", bbox_inches="tight"); plt.close(fig)
def altlik(fig, ax, n, y=-.03): fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=n, bbox_to_anchor=(.5, y))

def temiz_dogru(R):  # ön kayıt: pozitif = temizde doğru; negatif = aynı soruların hedef koşulu
    return {r["id"] for r in R if r["cond"] == "clean" and match(r["answer"], r["gold"])}

def veri():
    fig, (x, y) = plt.subplots(1, 2, figsize=(6.5, 2.4), gridspec_kw={"width_ratios": [1.25, 1]})
    ad = ["Doğrulama bölümü", "Süzgeç sonrası", "Test örneklemi"]; n = [7405, 525, len(TEST)]  # ilk ikisi seçim kaydından
    x.barh(ad, n, color=RENK[0]); x.invert_yaxis(); x.set_xlim(0, 9000); x.set_title("(a) Seçim hunisi")
    for i, v in enumerate(n): x.text(v + 120, i, str(v), va="center")
    c = collections.Counter(t["cls"] for t in TEST)
    ad = ["Tarih", "Yıl", "Sayı", "Sayı sözcüğü"]; n = [c[k] for k in ("date", "year", "num", "numword")]
    y.barh(ad, n, color=RENK[1]); y.invert_yaxis(); y.set_xlim(0, 105); y.set_title(f"(b) Cevap türü (n={len(TEST)})")
    for i, v in enumerate(n): y.text(v + 2, i, str(v), va="center")
    fig.tight_layout(w_pad=1.5); kaydet(fig, "sekil1_veri")

def cekimserlik():
    M = ["plain_abst", "ans_ver", "sent_ver", "claim_ver", "budget_ver"]; K = ["clean", "missing", "conflict"]
    fig, eks = plt.subplots(2, 1, figsize=(6.5, 4.3), sharex=True)
    for b, ax in enumerate(eks):
        for i, m in enumerate(M):
            y = np.array([100 * np.mean([bool(r[m]["abstain"]) for r in BLOK[b] if r["cond"] == k]) for k in K])
            ga = np.array([wilson(round(v), 100) for v in y]) * 100
            ax.bar(np.arange(3) + (i-2)*.16, y, .16, color=RENK[i], label=m,
                   yerr=[y - ga[:, 0], ga[:, 1] - y], error_kw={"lw": .7}, capsize=1.5)
        ax.set_ylim(0, 105); ax.set_ylabel("Çekimserlik (%)"); ax.set_title(f"Blok {b+1}", loc="left")
    eks[1].set_xticks(range(3), ["Temiz", "Eksik", "Çelişkili"])
    altlik(fig, eks[0], 5); fig.tight_layout(rect=(0, .03, 1, 1)); kaydet(fig, "sekil2_cekimserlik")

YONTEM = ["logprob(min)", "ans_ver", "sent_ver", "claim_ver"]

def risk_kapsam():
    fig, eks = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True)
    for b, ax in enumerate(eks):
        C = [r for r in BLOK[b] if r["cond"] == "clean"]
        hata = np.array([not match(r["answer"], r["gold"]) for r in C])
        for i, m in enumerate(YONTEM):
            s = np.array([SCORES[m](r) for r in C])
            K = [s >= e for e in np.unique(s)[::-1]]
            K = [k for k in K if k.sum() >= 10]  # çok küçük kapsamlarda oran kararsız
            ax.plot([k.sum() for k in K], [100 * hata[k].mean() for k in K], color=RENK[i], lw=1.2,
                    marker=None if i == 0 else ISARET[i], ms=5, label=m)
        ax.axhline(100 * hata.mean(), color="gray", ls="--", lw=.8, label="çekimsiz (plain)")
        ax.set_title(f"Blok {b+1}"); ax.set_xlabel("Kapsam (%)"); ax.set_xlim(8, 102); ax.set_ylim(0, 45)
    eks[0].set_ylabel("Cevaplananlarda hata (%)")
    altlik(fig, eks[0], 5, -.06); fig.tight_layout(); kaydet(fig, "sekil3_risk_kapsam")

def fark():
    from turduyarli import tur_duyarli
    import tezlib.confirmatory as CF
    S = []
    for ad, olcut, eslenik in (("Ön kayıt (eşlenik)", match, True), ("Kod: tüm negatifler", match, False),
                               ("Tür duyarlı, tüm neg.", tur_duyarli, False), ("Tür duyarlı, eşlenik", tur_duyarli, True)):
        CF.match = olcut; satir = [ad]
        for diger in ("sent_ver", "logprob(min)"):
            for R in BLOK:
                if eslenik:
                    g = {r["id"] for r in R if r["cond"] == "clean" and olcut(r["answer"], r["gold"])}
                    R = [r for r in R if r["cond"] == "clean" or r["id"] in g]
                d = paired_auroc_diff(R, "claim_ver", diger, "conflict"); satir.append((d["diff"], d["lo"], d["hi"]))
        S.append(satir)
    CF.match = match
    fig, eks = plt.subplots(1, 2, figsize=(6.5, 2.7), sharey=True, sharex=True)
    for j, ax in enumerate(eks):
        for i, s in enumerate(S):
            for b in (0, 1):
                f, lo, hi = s[1 + 2*j + b]
                ax.errorbar(f, i + (b-.5)*.28, xerr=[[f-lo], [hi-f]], fmt=ISARET[b], color=RENK[b], capsize=2, lw=1,
                            label=f"Blok {b+1}" if i == 0 else None)
        ax.axvline(0, color="gray", ls="--", lw=.8); ax.xaxis.set_major_formatter(virgul); ax.set_xlabel("AUROC farkı")
        ax.set_title(["P1: claim_ver − sent_ver", "P2: claim_ver − logprob(min)"][j])
    eks[0].set_yticks(range(4), [s[0] for s in S]); eks[0].invert_yaxis()
    altlik(fig, eks[0], 2, -.06); fig.tight_layout(); kaydet(fig, "sekil4_fark")

def roc():
    fig, eks = plt.subplots(1, 2, figsize=(6.5, 3.5), sharey=True)
    for b, ax in enumerate(eks):
        g = temiz_dogru(BLOK[b])
        poz = [r for r in BLOK[b] if r["cond"] == "clean" and r["id"] in g]
        neg = [r for r in BLOK[b] if r["cond"] == "conflict" and r["id"] in g]
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=.8)
        for i, m in enumerate(YONTEM):
            p = np.array([SCORES[m](r) for r in poz]); n = np.array([SCORES[m](r) for r in neg])
            t = np.r_[np.inf, np.unique(np.r_[p, n])[::-1]]
            ax.plot([(n >= e).mean() for e in t], [(p >= e).mean() for e in t], color=RENK[i], lw=1.3,
                    label=m)
            if i:  # ikili kuralın (tümü SUPPORTED) çalışma noktası
                ax.plot((n >= 1).mean(), (p >= 1).mean(), ISARET[i], color=RENK[i], ms=6)
        ax.set_title(f"Blok {b+1} (n={len(g)}+{len(g)})"); ax.set_xlabel("Yanlış pozitif oranı")
        ax.set_xlim(0, 1.01); ax.set_ylim(0, 1.01); ax.set_aspect("equal")
        ax.xaxis.set_major_formatter(virgul); ax.yaxis.set_major_formatter(virgul)
    eks[0].set_ylabel("Doğru pozitif oranı")
    altlik(fig, eks[0], 4, -.08); fig.tight_layout(); kaydet(fig, "sekil5_roc")

for f in (veri, cekimserlik, risk_kapsam, fark, roc): f()
