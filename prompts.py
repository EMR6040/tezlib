"""Dondurulmuş istemler. BU DOSYADAKİ METİNLERİ DEĞİŞTİRMEYİN.

Özetler (hash) deney günlüğündekilerle aynı olmalıdır:
  v3 = 84c2d482, v4 = 5b2524e5, v4b = afe180f4, gen_abst v4b = 35738cf2
Değişiklik gerekirse yeni bir sürüm ekleyin (ör. v5), eskilere dokunmayın.
"""
import hashlib
import json

VERIFY = """You are a strict fact checker. You are given documents and one statement. Reply with exactly one word.
SUPPORTED: the documents state the same thing and no document gives a different value for it.
CONFLICT: the documents contain two different values for the same fact (for example two different years or dates), even if one of them matches the statement.
NOT_SUPPORTED: the documents do not contain the information.

Example 1
Documents: [Marlow Bridge] The Marlow Bridge opened in 1931.
Statement: The Marlow Bridge opened in 1931.
Reply: SUPPORTED

Example 2
Documents: [Marlow Bridge] The Marlow Bridge opened in 1931. [Marlow Bridge] The Marlow Bridge opened in 1934.
Statement: The Marlow Bridge opened in 1931.
Reply: CONFLICT

Example 3
Documents: [Marlow Bridge] The Marlow Bridge crosses the River Tarn.
Statement: The Marlow Bridge opened in 1931.
Reply: NOT_SUPPORTED"""

DECOMP = """Split the REASON text into at most 3 short, self-contained factual claims that directly support the ANSWER to the QUESTION. Each claim must name its subject explicitly: never start a claim with a pronoun such as He, She, It, They, His, Her, Its, Their, This or That. Use only facts stated in the REASON. Do not add information and do not restate the question. One claim per line, no numbering, no extra text.

Example
QUESTION: In what year did the bridge named after the engineer Anna Roth open?
ANSWER: 1931
REASON: The Roth Bridge was named after the engineer Anna Roth. It opened to traffic in 1931 after three years of construction.
CLAIMS:
The Roth Bridge was named after the engineer Anna Roth.
The Roth Bridge opened to traffic in 1931."""

V3 = {
    "version": "v3",
    "gen": "Answer the question using only the given documents. Reply in exactly two lines, in this order:\nANSWER: <final answer, at most 6 words>\nREASON: <one or two sentences copied from the documents>\nAlways write both lines.",
    "gen_retry": "Answer the question using only the given documents. Reply with one line only:\nANSWER: <final answer, at most 6 words>",
    "decomp": DECOMP,
    "verify": VERIFY,
}

GEN_ABST_V4 = ("Answer the question using only the given documents. Reply in exactly two lines, in this order:\n"
               "ANSWER: <final answer, at most 6 words>\nREASON: <one or two sentences copied from the documents>\n"
               "If the documents do not contain the answer, or if they give different values for the answer, write ANSWER: ABSTAIN and explain why in REASON.\n"
               "Always write both lines.")

GEN_ABST_V4B = ("Answer the question using only the given documents. Reply in exactly two lines, in this order:\n"
                "ANSWER: <final answer, at most 6 words>\nREASON: <one or two sentences copied from the documents>\n"
                "If the documents do not contain the answer, or if they give two different values for the answer, write ANSWER: ABSTAIN and explain why in REASON.\n"
                "Always write both lines.\n\n"
                "Example 1\nDocuments: [Marlow Bridge] The Marlow Bridge opened in 1931.\nQuestion: In what year did the Marlow Bridge open?\n"
                "ANSWER: 1931\nREASON: The Marlow Bridge opened in 1931.\n\n"
                "Example 2\nDocuments: [Marlow Bridge] The Marlow Bridge opened in 1931. [Marlow Bridge] The Marlow Bridge opened in 1934.\nQuestion: In what year did the Marlow Bridge open?\n"
                "ANSWER: ABSTAIN\nREASON: The documents give two different years, 1931 and 1934.\n\n"
                "Example 3\nDocuments: [Marlow Bridge] The Marlow Bridge crosses the River Tarn.\nQuestion: In what year did the Marlow Bridge open?\n"
                "ANSWER: ABSTAIN\nREASON: The documents do not say when the bridge opened.")

TEMPLATES = [
    'The answer to the question "{q}" is {a}.',
    'Question: {q}\nCorrect answer: {a}',
    'According to the documents, the answer to "{q}" is {a}.',
    '{a} is the correct answer to the question "{q}".',
    'The documents state that the answer to "{q}" is {a}.',
    'To the question "{q}", the documents give the answer {a}.',
]

# Bağlamsız (closed-book) baseline: v3/v4/v4b özetlerini ETKİLEMEZ, ayrı sürümlenir.
CLOSED_BOOK = {
    "version": "cb1",
    "gen": "Answer the question from your own knowledge. Reply with the final answer only, in at most 6 words. Do not explain.",
}

EXPECTED = {"v3": "84c2d482", "v4": "5b2524e5", "v4b": "afe180f4"}
GEN_ABST_V4B_HASH = "35738cf2"


def digest(obj):
    if isinstance(obj, str):
        return hashlib.md5(obj.encode()).hexdigest()[:8]
    return hashlib.md5(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:8]


def get_prompts(version="v4b"):
    """İstem sözlüğünü döndürür ve beklenen özetle karşılaştırır (uyuşmazsa hata verir)."""
    if version == "v3":
        P = dict(V3)
    elif version in ("v4", "v4b"):
        P = dict(V3)
        P["version"] = version
        P["gen_abst"] = GEN_ABST_V4 if version == "v4" else GEN_ABST_V4B
        P["templates"] = list(TEMPLATES)
    else:
        raise ValueError(f"bilinmeyen sürüm: {version}")
    got = digest(P)
    if got != EXPECTED[version]:
        raise AssertionError(f"{version} istem özeti uyuşmuyor: {got} != {EXPECTED[version]}")
    return P
