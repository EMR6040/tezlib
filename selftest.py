"""Sahte bir modelle hattı sınar (GPU ve model gerekmez). Çalıştırma: python -m tezlib.selftest

Kontrol eder: istem özetleri, her yolda sözlük dönmesi, kaydet-ve-devam mekanizması,
test koruması, analiz fonksiyonları.
"""
import json
import os
import tempfile

from . import analysis, pipeline as PL, prompts as PR


class FakeLLM:
    """Yalnızca sistem istemine bakarak sabit cevaplar üretir."""

    def __init__(self, P, no_answer_label=False):
        self.P, self.calls = P, 0
        self.no_answer_label = no_answer_label

    @staticmethod
    def _wrap(text, lp=-0.1):
        toks = list(text)
        return {"text": text, "lp": [lp] * len(toks), "toks": toks, "s": 0.01}

    def chat(self, system, user, max_new=64):
        self.calls += 1
        P = self.P
        if system == P["gen"]:
            if self.no_answer_label:
                return self._wrap("1952\nREASON: Bob was born in 1952. Bob lived in Ohio.")
            return self._wrap("ANSWER: 1952\nREASON: Bob was born in 1952. He lived in Ohio. Bob likes tea.")
        if system == P["gen_retry"]:
            return self._wrap("ANSWER: 1952")
        if system == P["gen_abst"]:
            return self._wrap("ANSWER: ABSTAIN\nREASON: The documents do not say.")
        if system == P["decomp"]:
            return self._wrap("Bob was born in 1952.\nHe lived in Ohio.\nBob likes tea.")
        if system == P["verify"]:
            return self._wrap("SUPPORTED", -0.2)
        raise AssertionError("bilinmeyen sistem istemi")


def make_rec(i):
    mk = lambda sents: {"title": ["Bob"] * len(sents), "sentences": [[s] for s in sents]}
    return {"id": f"r{i}", "question": "In what year was Bob born?", "gold": "1952", "alt": "1949",
            "alt_after": i % 2 == 0,
            "contexts": {"clean": mk(["Bob was born in 1952."]),
                         "missing": mk(["Bob lived in Ohio."]),
                         "conflict": mk(["Bob was born in 1952.", "Bob was born in 1949."])}}


def main():
    # 1) istem özetleri
    for v in ("v3", "v4", "v4b"):
        PR.get_prompts(v)
    assert PR.digest(PR.GEN_ABST_V4B) == PR.GEN_ABST_V4B_HASH
    print("1) istem özetleri tamam (84c2d482, 5b2524e5, afe180f4, 35738cf2)")

    P = PR.get_prompts("v4b")
    llm = FakeLLM(P)
    tmp = tempfile.mkdtemp()

    # 2) tek hat: sözlük döner, anahtarlar tam, çağrı sayıları tutarlı
    r = PL.pipeline(make_rec(0), "clean", llm, P)
    assert isinstance(r, dict)
    need = ["plain", "plain_abst", "ans_ver", "claim_ver", "sent_ver", "budget_ver", "fmt_raw", "ans_min_lp"]
    assert all(k in r for k in need), "eksik anahtar"
    assert r["plain_abst"]["abstain"] is True
    assert r["claim_ver"]["calls"] == r["budget_ver"]["calls"], "claim_ver ve budget_ver çağrı sayısı eşit olmalı"
    assert r["dropped_claims"] == 1, "zamirli iddia atılmalı"
    assert abs(r["ans_min_lp"] - (-0.1)) < 1e-9, "cevap-yalnız logprob hesabı"
    assert len(r["ans_lps"]) == 4, "cevap aralığında 4 token (1952) olmalı"
    print("2) tek hat tamam | çağrılar:", {m: r[m]["calls"] for m in PL.METHODS})

    # 3) etiketsiz cevap ayrıştırması ve format_fail yolu
    r2 = PL.pipeline(make_rec(1), "clean", FakeLLM(P, no_answer_label=True), P)
    assert r2["answer"] == "1952" and not r2["format_fail"] and not r2["strict_fmt"]
    print("3) etiketsiz cevap ayrıştırması tamam")

    # 4) koşu ve devam
    recs = [make_rec(i) for i in range(4)]
    out = PL.run_set("dev_selftest", recs, llm, P, outdir=tmp)
    assert len(out) == 12
    n_before = llm.calls
    out2 = PL.run_set("dev_selftest", recs, llm, P, outdir=tmp)
    assert llm.calls == n_before and len(out2) == 12, "devam: biten kayıtlar yeniden çalıştırılmamalı"
    print("4) koşu ve devam tamam (12 hat, ikinci çağrıda 0 yeni hesaplama)")

    # 5) null satırı koruması
    path = [os.path.join(tmp, f) for f in os.listdir(tmp)][0]
    with open(path, "a") as f:
        f.write("null\n")
    assert len(PL._read_jsonl_ok(path)) == 12
    print("5) null satırları atlanıyor")

    # 6) test koruması: ön kayıt yok / kod özeti yanlış / doğru
    from .version import code_hash
    pre = os.path.join(tmp, "prereg.json")
    def expect_fail(txt):
        try:
            PL.run_set("test_block1", recs[:1], llm, P, outdir=tmp, version="v4b", prereg_path=pre)
        except AssertionError as e:
            assert txt in str(e), str(e)
            return
        raise SystemExit("test koruması çalışmadı: " + txt)
    expect_fail("prereg.json")
    with open(pre, "w") as f:
        json.dump({"code_hash": "yanlis", "prompts_digest": PR.digest(P)}, f)
    expect_fail("kod özeti")
    with open(pre, "w") as f:
        json.dump({"code_hash": code_hash(), "prompts_digest": "yanlis"}, f)
    expect_fail("istem özeti")
    with open(pre, "w") as f:
        json.dump({"code_hash": code_hash(), "prompts_digest": PR.digest(P)}, f)
    t_out = PL.run_set("test_block1", recs[:1], llm, P, outdir=tmp, version="v4b", prereg_path=pre)
    assert len(t_out) == 3
    print("6) test koruması tamam (ön kayıt yok, kod özeti yanlış, istem özeti yanlış: reddedildi; doğruysa çalıştı)")

    # 7) analiz fonksiyonları (yeterli veri varsa hata vermeden çalışır)
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        analysis.summarize(out)
        analysis.auroc_table(out)
        analysis.same_coverage(out)
    print("7) analiz fonksiyonları tamam")

    # 7b) onaylayıcı analiz (sentetik veriyle: temiz skorlar yüksek, eksik ve çelişkili düşük)
    import random
    from . import confirmatory as CF
    rng = random.Random(1)
    syn = []
    for i in range(60):
        for cond in ("clean", "missing", "conflict"):
            good = cond == "clean"
            def lab(p_sup):
                return ["SUPPORTED" if rng.random() < p_sup else "NOT_SUPPORTED" for _ in range(rng.randint(1, 3))]
            p = 0.85 if good else 0.35
            row = {"id": f"s{i}", "cond": cond, "gold": "1952", "alt": "1949", "format_fail": False,
                   "answer": "1952" if (good or rng.random() < 0.5) else "1949",
                   "ans_min_lp": rng.gauss(-0.1 if good else -0.4, 0.2),
                   "plain": {"abstain": False, "calls": 1, "s": 1.0},
                   "plain_abst": {"abstain": (not good) and rng.random() < 0.3, "answer": "1952", "calls": 1, "s": 1.0}}
            for m in ("ans_ver", "sent_ver", "claim_ver", "budget_ver"):
                L = lab(p)
                row[m] = {"abstain": any(x != "SUPPORTED" for x in L), "labels": L, "calls": len(L) + 1, "s": 1.0}
            syn.append(row)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        CF.report(syn, "sentetik")
    txt = buf.getvalue()
    assert "BİRİNCİL" in txt and "McNemar" in txt
    r_ = CF.paired_auroc_diff(syn, "claim_ver", "logprob(min)", "conflict")
    assert r_["lo"] <= r_["diff"] <= r_["hi"], "bootstrap aralığı nokta tahmini içermeli"
    assert abs(CF.mcnemar_exact(5, 5) - 1.0) < 1e-9 and CF.mcnemar_exact(0, 8) < 0.01
    lo, hi = CF.wilson(10, 20)
    assert 0.29 < lo < 0.31 and 0.69 < hi < 0.71
    print("7b) onaylayıcı analiz tamam")

    # 8) bağlamsız baseline
    cb = PL.closed_book(make_rec(0), type("L", (), {"chat": lambda s, a, b, max_new=0: FakeLLM._wrap("1952")})(), PR.CLOSED_BOOK)
    assert cb["answer"] == "1952"
    print("8) bağlamsız baseline tamam")
    print("\nTÜM KONTROLLER GEÇTİ")


if __name__ == "__main__":
    main()
