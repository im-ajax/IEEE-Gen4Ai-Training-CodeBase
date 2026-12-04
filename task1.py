"""
Liverpool zones QA - deterministic, fast, exact.

Design:
  * All numbers come from geopandas (EPSG:27700), never from an LLM.
  * Answers are built from templates -> 0 LLM calls, 0 tokens, ~milliseconds per question.
  * Optional LLM (OFF by default) is only used to rephrase, and is lazy-loaded.
"""
import re
import zipfile
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import geopandas as gpd

# ----------------------------------------------------------------- config
TARGET_FILE = "SRC_4b81bb5b1c48__zones-2026-06-23.geojson"
SHORT_FILE = "zones-2026-06-23.geojson"
SRC_ID = "SRC_4b81bb5b1c48"
CRS_NAME = "British National Grid (EPSG:27700)"
USE_LLM_PHRASING = False          # keep False for max speed/accuracy
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

INPUT_ROOT = Path("/kaggle/input") if Path("/kaggle/input").exists() else Path(".")
WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")

UNITS = {  # key: (m2 per unit, label, symbol)
    "ha": (10_000.0, "hectares", "ha"),
    "m2": (1.0, "square metres", "m²"),
    "km2": (1_000_000.0, "square kilometres", "km²"),
    "acre": (4046.8564224, "acres", "acres"),
}
WORD_NUM = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


# ----------------------------------------------------------------- data
def locate_geojson() -> str:
    pat = f"*{TARGET_FILE}"
    for root in (INPUT_ROOT, WORK_DIR):
        hit = next(root.rglob(pat), None)
        if hit:
            return str(hit)
    # not found: extract ONLY the target member from any zip (not everything)
    for zpath in INPUT_ROOT.rglob("*.zip"):
        try:
            with zipfile.ZipFile(zpath) as zf:
                for name in zf.namelist():
                    if name.endswith(TARGET_FILE):
                        zf.extract(name, WORK_DIR)
        except Exception:
            continue
    hit = next(WORK_DIR.rglob(pat), None)
    if hit:
        return str(hit)
    raise FileNotFoundError(
        f"Could not find {TARGET_FILE} in {INPUT_ROOT}. "
        "Add SourceMaterials.zip or the sources folder via '+ Add Input'."
    )


GEOJSON = locate_geojson()
print(f"Loaded GeoJSON from: {GEOJSON}")

gdf = gpd.read_file(GEOJSON)
if gdf.crs is None:                       # GeoJSON default per RFC 7946
    gdf = gdf.set_crs(epsg=4326)
gdf = gdf.to_crs(epsg=27700)              # NO geometry repair (by design)
gdf["ref_clean"] = gdf["reference"].astype(str).str.strip()
gdf["_area"] = gdf.geometry.area
gdf["_valid"] = gdf.geometry.is_valid

# Precompute everything once -> O(1) lookups. Duplicate references are SUMMED
# (original code silently took only the first row).
_grp = gdf.groupby("ref_clean")
AREA_M2 = _grp["_area"].sum().to_dict()
N_FEATURES = _grp.size().to_dict()
ALL_VALID = _grp["_valid"].all().to_dict()
CANON = {r.lower(): r for r in AREA_M2 if r}          # case-insensitive -> canonical
VALID_REFS = set(CANON.values())

REF_RE = re.compile(
    r"(?<!\w)(" + "|".join(re.escape(r) for r in sorted(CANON.values(), key=len, reverse=True)) + r")(?!\w)",
    re.I,
) if CANON else None

NAME_MAP = {}
if "name" in gdf.columns:
    for ref, nm in zip(gdf["ref_clean"], gdf["name"]):
        nm = str(nm).strip().lower()
        if len(nm) >= 6 and nm != "none":
            NAME_MAP[nm] = ref
NAME_RE = re.compile(
    r"(?<!\w)(" + "|".join(re.escape(n) for n in sorted(NAME_MAP, key=len, reverse=True)) + r")(?!\w)", re.I
) if NAME_MAP else None

# generic "looks like a zone code" detector, used to report unknown codes (e.g. 9999/Z9)
CODE_LIKE = re.compile(r"(?<![\w.])(?=[A-Za-z0-9/\-]*\d)(?=[A-Za-z0-9/\-]*[A-Za-z])[A-Za-z0-9]+(?:[/\-][A-Za-z0-9]+)+(?![\w.])")


# ----------------------------------------------------------------- parsing helpers
def extract_refs(question: str):
    """Return (valid_refs_in_order, unknown_code_like_tokens)."""
    refs, spans = [], []
    if REF_RE:
        for m in REF_RE.finditer(question):
            refs.append((m.start(), CANON[m.group(1).lower()]))
            spans.append((m.start(), m.end()))
    if not refs and NAME_RE:                                  # fall back to zone names
        for m in NAME_RE.finditer(question):
            refs.append((m.start(), NAME_MAP[m.group(1).lower()]))
    ordered = list(dict.fromkeys(r for _, r in sorted(refs)))

    unknown = []
    if not ordered:
        cleaned = re.sub(r"\S+\.(geojson|json|zip)\b", " ", question, flags=re.I)
        cleaned = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", cleaned)
        unknown = list(dict.fromkeys(m.group(0) for m in CODE_LIKE.finditer(cleaned)))
    return ordered, unknown


def parse_unit(question: str) -> str:
    q = question.lower()
    if re.search(r"km²|km2|square kilomet|sq\.?\s*km", q):
        return "km2"
    if re.search(r"acre", q):
        return "acre"
    if re.search(r"square met|sq\.?\s*m\b|m²|\bm2\b", q) and "hectare" not in q:
        return "m2"
    return "ha"


def parse_decimals(question: str, value_in_unit: float) -> int:
    q = question.lower()
    if re.search(r"nearest (whole|integer)|whole number|integer|no decimal|0 decimal", q):
        return 0
    m = re.search(r"(\d+|zero|one|two|three|four|five|six)\s*(?:decimal\s*places?|d\.?\s?p\.?\b|dp\b)", q)
    if m:
        v = m.group(1)
        return int(v) if v.isdigit() else WORD_NUM[v]
    return 4 if value_in_unit < 0.1 else 2


def fmt(x: float, dec: int) -> str:
    """Round-half-up (what humans expect) instead of float banker's/binary rounding."""
    q = Decimal(1).scaleb(-dec)
    return str(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))


def wants_sum(question: str) -> bool:
    return bool(re.search(r"\b(total|combined|sum|together|altogether)\b", question, re.I))


# ----------------------------------------------------------------- answering
def answer_question(question: str):
    refs, unknown = extract_refs(question)

    if not refs:
        if unknown:
            return (f"No matching published geometry found in {SHORT_FILE} for reference(s): "
                    f"{', '.join(unknown)}.", [], 0, 0)
        return "Insufficient information: no Liverpool zone reference was identified.", [], 0, 0

    unit = parse_unit(question)
    per_unit, label, sym = UNITS[unit]
    val = {r: AREA_M2[r] / per_unit for r in refs}
    ref_note = lambda r: f"properties.reference={r}"

    evidence_builder = lambda r, dec: (
        f"- {SRC_ID} | {SHORT_FILE}, {ref_note(r)} | Published polygon area is "
        f"{fmt(val[r], dec)} {label} ({AREA_M2[r]:.2f} m²) in EPSG:27700"
        + (f" (sum of {N_FEATURES[r]} features)" if N_FEATURES[r] > 1 else "")
    )
    warn = [r for r in refs if not ALL_VALID[r]]
    warn_txt = (f" Note: geometry for {', '.join(warn)} is invalid in the source and was not repaired."
                if warn else "")
    tail = f"calculated from {SHORT_FILE} in {CRS_NAME} metres"

    # ---- single zone
    if len(refs) == 1:
        r = refs[0]
        dec = parse_decimals(question, val[r])
        extra = "" if unit == "m2" else f" ({AREA_M2[r]:.2f} m²)"
        ans = f"Zone {r} has an area of {fmt(val[r], dec)} {label}{extra}, {tail}.{warn_txt}"
        return ans, [evidence_builder(r, dec)], 0, 0

    # ---- two or more zones
    total = sum(val.values())
    dec = parse_decimals(question, min(val.values()))
    ranked = sorted(refs, key=lambda r: AREA_M2[r], reverse=True)
    parts = "; ".join(f"{r}: {fmt(val[r], dec)} {label}" for r in refs)

    if wants_sum(question):
        ans = f"The combined area of {', '.join(refs)} is {fmt(total, dec)} {label} ({parts}), {tail}.{warn_txt}"
    elif len(refs) == 2:
        big, small = ranked
        diff = val[big] - val[small]                       # difference from unrounded values
        dec = parse_decimals(question, diff)
        if AREA_M2[big] == AREA_M2[small]:
            ans = f"Zones {big} and {small} have identical areas ({fmt(val[big], dec)} {label}), {tail}."
        else:
            parts = f"{big}: {fmt(val[big], dec)} {label}; {small}: {fmt(val[small], dec)} {label}"
            ans = (f"{big} is larger than {small} by {fmt(diff, dec)} {label} "
                   f"({parts}), {tail}.{warn_txt}")
    else:
        ans = (f"Largest: {ranked[0]}; smallest: {ranked[-1]}. Areas - {parts}; "
               f"range {fmt(val[ranked[0]] - val[ranked[-1]], dec)} {label}, {tail}.{warn_txt}")

    return ans, [evidence_builder(r, dec) for r in refs], 0, 0


# ----------------------------------------------------------------- optional LLM phrasing
_llm = None
def llm_rephrase(question: str, facts_answer: str, max_new_tokens=90):
    """Only used if USE_LLM_PHRASING=True. Lazy-loads the model on first use."""
    global _llm
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    if _llm is None:
        tok = AutoTokenizer.from_pretrained(MODEL_ID)
        mdl = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto").eval()
        _llm = (tok, mdl)
    tok, mdl = _llm
    prompt = (f"QUESTION: {question}\nVERIFIED ANSWER: {facts_answer}\n"
              "Rewrite as one concise sentence. Keep every number, unit, zone code and filename EXACTLY.")
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    inp = tok(text, return_tensors="pt").to(mdl.device)
    with torch.no_grad():
        out = mdl.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
    new = out[0][inp["input_ids"].shape[1]:]
    return tok.decode(new, skip_special_tokens=True).strip(), len(new)


def ask(question: str):
    ans, ev, calls, toks = answer_question(question)
    if USE_LLM_PHRASING and ev:
        new_ans, toks = llm_rephrase(question, ans)
        # safety net: reject rewrite if it dropped any verified number/code
        must = re.findall(r"\d[\d.,]*|\b[\w]+/[\w]+\b", ans)
        ans = new_ans if all(m.rstrip('.,') in new_ans for m in must) else ans
        calls = 1
    return ans, ev, calls, toks


# ----------------------------------------------------------------- CLI
if __name__ == "__main__" or True:
    print(f"Ready ({len(VALID_REFS)} zones). Type 'quit' to stop.\n")
    while True:
        q = input("Ask a question: ").strip()
        if not q or q.lower() in ("quit", "exit", "q"):
            break
        ans, ev, calls, total_tok = ask(q)
        print(f"\nANSWER:\n{ans}\n")
        if ev:
            print("### Evidence\n" + "\n".join(ev))
        print(f"\n[Calls: {calls}/15 | Tokens: {total_tok}/12000]\n" + "-" * 60)