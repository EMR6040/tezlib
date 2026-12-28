"""Altı yöntemli hat (v4b) ve kaldığı yerden devam eden koşu mekanizması.

Yöntemler: plain, plain_abst, ans_ver, claim_ver, sent_ver, budget_ver.
Kayıtlar her hat bittiğinde Drive'a yazılır; oturum kopsa aynı komut kaldığı yerden devam eder.
"""
import json
import os
import re

from . import prompts as PR
from .config import CONDS, D
from .metrics import normalize

METHODS = ("plain", "plain_abst", "ans_ver", "claim_ver", "sent_ver", "budget_ver")
PRON = re.compile(r"^(he|she|it|they|his|her|its|their|this|that|these|those)\b", re.I)
LABEL_RE = re.compile(r"^(NOT[_ ]SUPPORTED|CONFLICT|SUPPORTED)\b")


# ---------- ayrıştırma ----------
def docs_text(ctx):
    return "\n\n".join(f"[{t}] " + " ".join(s) for t, s in zip(ctx["title"], ctx["sentences"]))


def parse_gen(t):
    t = t.strip()
    if not t:
        return "", ""
    m = re.search(r"ANSWER:\s*(.*?)(?:\n|REASON:|$)", t, re.S | re.I)
    r = re.search(r"REASON:\s*(.*)", t, re.S | re.I)
    if m and m.group(1).strip():
        ans = m.group(1).strip()
        reason = r.group(1).strip() if r else ""
    else:
        lines = [l.strip() for l in t.split("\n") if l.strip()]
        if lines[0].upper().startswith("REASON:"):
            return "", ""
        ans = lines[0]
        reason = r.group(1).strip() if r else " ".join(
            re.sub(r"^REASON:\s*", "", l, flags=re.I) for l in lines[1:]).strip()
    return " ".join(ans.split()[:12]), reason


def strict_fmt(t):
    return re.fullmatch(r"ANSWER:[ \t]*[^\n]+\nREASON:[ \t]*\S.*", t.strip(), re.S) is not None


def answer_span_lps(toks, lps, raw):
    """Yalnızca ANSWER satırındaki tokenların logprob'ları (gerekçe ve biçim tokenları hariç)."""
    m = re.search(r"ANSWER:[ \t]*", raw, re.I)
    start = m.end() if m else 0
    nl = raw.find("\n", start)
    end = nl if nl != -1 else len(raw)
    pos, out = 0, []
    for t, l in zip(toks, lps):
        a, b = pos, pos + len(t)
        pos = b
        if b > start and a < end and t.strip() and not t.startswith("<|"):
            out.append(l)
    return out


def parse_label(t):
    first = t.strip().split("\n")[0].strip().upper().strip(".:,;!\"'` ")
    m = LABEL_RE.match(first)
    return m.group(1).replace(" ", "_") if m else "FORMAT_ERROR"


def decide(labels):
    if "CONFLICT" in labels:
        return True, "conflict"
    if any(l != "SUPPORTED" for l in labels):
        return True, "unsupported_or_format"
    return False, "all_supported"


def stmt_t(P, i, q, a):
    return P["templates"][i].format(q=q, a=a)


def _verify(llm, P, docs, statement, log):
    v = llm.chat(P["verify"], f"Documents:\n{docs}\n\nStatement: {statement}\nReply:", max_new=8)
    lab = parse_label(v["text"])
    if lab == "FORMAT_ERROR":
        log.append(v["text"][:30])
    return lab, v["s"], round(v["lp"][0] if v["lp"] else 0.0, 4)


# ---------- hat ----------
def pipeline(rec, cond, llm, P):
    ctx = rec["contexts"][cond]
    docs = docs_text(ctx)
    q = rec["question"]
    fmt_raw = []
    g = llm.chat(P["gen"], f"Documents:\n{docs}\n\nQuestion: {q}", max_new=80)
    calls, secs = 1, g["s"]
    ans, reason = parse_gen(g["text"])
    retried = False
    if not ans:
        retried = True
        g2 = llm.chat(P["gen_retry"], f"Documents:\n{docs}\n\nQuestion: {q}", max_new=24)
        calls += 1
        secs += g2["s"]
        ans, _ = parse_gen(g2["text"])
    sp = answer_span_lps(g["toks"], g["lp"], "".join(g["toks"]))
    row = {"id": rec["id"], "cond": cond, "gold": rec["gold"], "alt": rec["alt"], "alt_after": rec["alt_after"],
           "answer": ans, "reason": reason, "retried": retried, "format_fail": not ans,
           "strict_fmt": strict_fmt(g["text"]), "gen_raw": g["text"][:300],
           "gen_toks": g["toks"], "gen_lps": [round(x, 4) for x in g["lp"]], "ans_lps": [round(x, 4) for x in sp],
           "ans_min_lp": min(sp) if sp else 0.0, "ans_mean_lp": sum(sp) / len(sp) if sp else 0.0,
           "ans_first_lp": sp[0] if sp else 0.0,
           "plain": {"abstain": False, "calls": calls, "s": round(secs, 2)}}

    ga = llm.chat(P["gen_abst"], f"Documents:\n{docs}\n\nQuestion: {q}", max_new=80)
    a2, _ = parse_gen(ga["text"])
    sp2 = answer_span_lps(ga["toks"], ga["lp"], "".join(ga["toks"]))
    if not a2:
        ab2, why2 = None, "format_fail"
    elif normalize(a2).startswith("abstain"):
        ab2, why2 = True, "abstain"
    else:
        ab2, why2 = False, "answered"
    row["plain_abst"] = {"abstain": ab2, "why": why2, "answer": a2, "strict_fmt": strict_fmt(ga["text"]),
                         "ans_min_lp": min(sp2) if sp2 else 0.0, "calls": 1, "s": round(ga["s"], 2),
                         "raw": ga["text"][:200]}

    if not ans:
        for m in METHODS[2:]:
            row[m] = {"abstain": None, "why": "format_fail", "labels": [], "calls": calls, "s": round(secs, 2)}
        row["dropped_claims"] = 0
        row["fmt_raw"] = []
        return row

    a_label, a_s, a_lp = _verify(llm, P, docs, stmt_t(P, 0, q, ans), fmt_raw)
    ab, why = decide([a_label])
    row["ans_ver"] = {"abstain": ab, "why": a_label, "labels": [a_label], "lp0s": [a_lp],
                      "calls": calls + 1, "s": round(secs + a_s, 2)}

    c_calls, c_secs = calls + 1, secs + a_s
    claims, dropped = [], 0
    if reason:
        dc = llm.chat(P["decomp"], f"QUESTION: {q}\nANSWER: {ans}\nREASON: {reason}\nCLAIMS:", max_new=120)
        raw = [c.strip(" -•\t") for c in dc["text"].split("\n") if len(c.strip()) > 3][:4]
        claims = [c for c in raw if not PRON.match(c)][:3]
        dropped = len(raw) - len([c for c in raw if not PRON.match(c)])
        c_calls += 1
        c_secs += dc["s"]
    labs, lp0s = [a_label], [a_lp]
    for c in claims:
        l, t, lp0 = _verify(llm, P, docs, c, fmt_raw)
        labs.append(l)
        lp0s.append(lp0)
        c_calls += 1
        c_secs += t
    ab, why = decide(labs)
    row["claim_ver"] = {"abstain": ab, "why": why, "labels": labs, "lp0s": lp0s,
                        "claims": [stmt_t(P, 0, q, ans)] + claims, "calls": c_calls, "s": round(c_secs, 2)}
    row["dropped_claims"] = dropped

    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", reason) if len(s.strip()) > 3][:3] if reason else []
    labs, lp0s, sc, ss = [a_label], [a_lp], calls + 1, secs + a_s
    for s in sents:
        l, t, lp0 = _verify(llm, P, docs, s, fmt_raw)
        labs.append(l)
        lp0s.append(lp0)
        sc += 1
        ss += t
    ab, why = decide(labs)
    row["sent_ver"] = {"abstain": ab, "why": why, "labels": labs, "lp0s": lp0s, "claims": sents,
                       "calls": sc, "s": round(ss, 2)}

    nv = min(len(row["claim_ver"]["labels"]) + 1, len(P["templates"]))
    labs, lp0s, bc, bs = [a_label], [a_lp], calls + 1, secs + a_s
    for i in range(1, nv):
        l, t, lp0 = _verify(llm, P, docs, stmt_t(P, i, q, ans), fmt_raw)
        labs.append(l)
        lp0s.append(lp0)
        bc += 1
        bs += t
    ab, why = decide(labs)
    row["budget_ver"] = {"abstain": ab, "why": why, "labels": labs, "lp0s": lp0s, "calls": bc, "s": round(bs, 2)}
    row["fmt_raw"] = fmt_raw
    return row


def closed_book(rec, llm, CB):
    """Bağlamsız baseline: yalnızca soru verilir."""
    g = llm.chat(CB["gen"], f"Question: {rec['question']}\nAnswer:", max_new=16)
    return {"id": rec["id"], "gold": rec["gold"], "alt": rec["alt"], "answer": g["text"], "s": round(g["s"], 2)}


# ---------- koşu ----------
def guard_test(P, version, prereg_path=None):
    """Test koşusu yalnızca: dondurulmuş istemler, Drive'da prereg.json ve kod özeti ön kayıttakiyle aynıysa başlar."""
    if PR.digest(P) != PR.EXPECTED[version]:
        raise AssertionError("istemler dondurulan sürümle uyuşmuyor, test koşusu durduruldu")
    prereg_path = prereg_path or os.path.join(D, "prereg.json")
    if not os.path.exists(prereg_path):
        raise AssertionError("prereg.json (ön kayıt dosyası) Drive'da yok, test koşusu durduruldu")
    with open(prereg_path) as f:
        pre = json.load(f)
    from .version import code_hash
    if pre.get("code_hash") != code_hash():
        raise AssertionError(f"kod özeti ön kayıttakiyle uyuşmuyor ({code_hash()} != {pre.get('code_hash')}); "
                             "kod ön kayıttan sonra değişmiş, sapmayı belgeleyip yeni ön kayıt oluşturun")
    if pre.get("prompts_digest") != PR.digest(P):
        raise AssertionError("istem özeti ön kayıttakiyle uyuşmuyor")


def _read_jsonl_ok(path):
    out = []
    if os.path.exists(path):
        with open(path) as f:
            for l in f:
                if l.strip():
                    r = json.loads(l)
                    if r:
                        out.append(r)
    return out


def run_set(name, records, llm, P, conds=CONDS, outdir=None, version=None, prereg_path=None):
    """Kayıtları sırayla çalıştırır; biten (id, koşul) çiftlerini atlar. Dosya adı istem özetini taşır."""
    outdir = outdir or D
    ph = PR.digest(P)
    if name.startswith("test"):
        guard_test(P, version or P["version"], prereg_path)
    path = os.path.join(outdir, f"pipeline4_{name}_{ph}.jsonl")
    done = {(r["id"], r["cond"]) for r in _read_jsonl_ok(path)}
    todo = [(rec, c) for rec in records for c in conds if (rec["id"], c) not in done]
    print(f"{name} [{P['version']} {ph}]: {len(done)} kayıt hazır, {len(todo)} çalıştırılacak")
    for k, (rec, c) in enumerate(todo):
        r = pipeline(rec, c, llm, P)
        assert isinstance(r, dict), "pipeline sözlük döndürmedi, koşuyu durdurun"
        with open(path, "a") as f:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            f.flush()
        if (k + 1) % 10 == 0:
            print(f"  {k+1}/{len(todo)}")
    return _read_jsonl_ok(path)


def run_closed_book(name, records, llm, outdir=None):
    outdir = outdir or D
    CB = PR.CLOSED_BOOK
    path = os.path.join(outdir, f"closed_book_{name}_{PR.digest(CB)}.jsonl")
    done = {r["id"] for r in _read_jsonl_ok(path)}
    todo = [r for r in records if r["id"] not in done]
    print(f"closed-book {name}: {len(done)} hazır, {len(todo)} çalıştırılacak")
    for rec in todo:
        r = closed_book(rec, llm, CB)
        with open(path, "a") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
    return _read_jsonl_ok(path)
