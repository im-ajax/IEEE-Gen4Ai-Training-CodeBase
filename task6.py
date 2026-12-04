import gc, re, warnings, zipfile, torch, pandas as pd, transformers
import xml.etree.ElementTree as ET
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

warnings.filterwarnings("ignore")
transformers.logging.set_verbosity_error()

if Path("/kaggle/input").exists():
    SEARCH_ROOTS = [Path("/kaggle/input"), Path("/kaggle/working")]
    WORK_DIR = Path("/kaggle/working")
else:
    BASE_DIR = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path(r"C:\Users\sania\Downloads\modelTraining")
    SEARCH_ROOTS = [BASE_DIR / "Archive", BASE_DIR]
    WORK_DIR = BASE_DIR / "Archive"

def find_file(pattern):
    for root in SEARCH_ROOTS:
        if root.exists():
            hits = list(root.rglob(pattern))
            if hits:
                return hits[0]
    for root in SEARCH_ROOTS:
        if root.exists():
            for zp in root.rglob("*.zip"):
                try:
                    with zipfile.ZipFile(zp, "r") as zf:
                        zf.extractall(WORK_DIR)
                except Exception:
                    pass
    hits = list(WORK_DIR.rglob(pattern))
    if not hits:
        raise FileNotFoundError(f"Could not find '{pattern}' in {SEARCH_ROOTS}")
    return hits[0]

TRAIN_CSV    = find_file("Train.csv")
MANIFEST_CSV = find_file("SourceManifest.csv")
MODEL_ID     = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_QID  = "2e0fb2b9-99d3-4f21-bf7a-a56489ce351a"

if (
    "mdl" not in globals()
    or "tokenizer" not in globals()
    or getattr(mdl.config, "_name_or_path", "") != MODEL_ID
):
    for var in ("mdl", "model", "base", "base_model", "tokenizer"):
        if var in globals():
            del globals()[var]
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    mdl = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    mdl.eval()

def llm_call(prompt, max_new_tokens=110):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt").to(mdl.device)
    with torch.no_grad():
        out = mdl.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

NS = {
    "table":  "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    "text":   "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
    "office": "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
}
CELL_TAGS      = {f"{{{NS['table']}}}table-cell", f"{{{NS['table']}}}covered-table-cell"}
TAG_LINE_BREAK = f"{{{NS['text']}}}line-break"
TAG_TAB        = f"{{{NS['text']}}}tab"
TAG_SPACE      = f"{{{NS['text']}}}s"
ATTR_SPACE_C   = f"{{{NS['text']}}}c"
ATTR_OFF_VAL   = f"{{{NS['office']}}}value"

def extract_elem_text(elem):
    parts = []
    if elem.text:
        parts.append(elem.text)
    for child in elem:
        if child.tag in (TAG_LINE_BREAK, TAG_TAB):
            parts.append(" ")
        elif child.tag == TAG_SPACE:
            parts.append(" " * int(child.attrib.get(ATTR_SPACE_C, 1)))
        else:
            parts.append(extract_elem_text(child))
        if child.tail:
            parts.append(child.tail)
    return "".join(parts)

def extract_cell_text(tc):
    ps = [extract_elem_text(p) for p in tc.findall("text:p", NS)]
    txt = re.sub(r"\s+", " ", " ".join(ps)).strip()
    if not txt and ATTR_OFF_VAL in tc.attrib:
        txt = tc.attrib[ATTR_OFF_VAL].strip()
    return txt

def read_ods_visible(ods_path):
    sheets = {}
    with zipfile.ZipFile(ods_path) as z:
        root = ET.fromstring(z.read("content.xml"))
    for tbl in root.findall(".//table:table", NS):
        name = tbl.attrib.get(f"{{{NS['table']}}}name", "Sheet")
        grid = []
        for tr in tbl.findall(".//table:table-row", NS):
            row_rep = int(tr.attrib.get(f"{{{NS['table']}}}number-rows-repeated", 1))
            vals = []
            for tc in tr:
                if tc.tag not in CELL_TAGS:
                    continue
                col_rep = int(tc.attrib.get(f"{{{NS['table']}}}number-columns-repeated", 1))
                text = extract_cell_text(tc)
                if col_rep > 50 and not text:
                    continue
                vals.extend([text] * min(col_rep, 50))
            while vals and vals[-1] == "":
                vals.pop()
            if row_rep > 100 and not vals:
                continue
            for _ in range(min(row_rep, 100)):
                grid.append(vals)
        sheets[name] = grid
    return sheets

train    = pd.read_csv(TRAIN_CSV, keep_default_na=False)
manifest = pd.read_csv(MANIFEST_CSV, keep_default_na=False)

t6_row     = train.loc[train["ID"] == DEFAULT_QID].iloc[0]
T6_CONTEXT = t6_row["Context"]

bus01_hits = manifest[manifest["Original_File"].str.lower() == "bus01.ods"]
if bus01_hits.empty:
    bus01_hits = manifest[manifest["File"].str.contains("bus01.ods", case=False)]
BUS01_PATH = find_file(f"*{Path(bus01_hits.iloc[0]['File']).name}")
ODS_SHEETS = read_ods_visible(BUS01_PATH)

def clean_label(s):
    s = re.sub(r"\[[^\]]*\]", " ", str(s))
    s = re.sub(
        r"\(\s*(?:millions?|thousands?|£m|£\s*millions?|%|per\s*cent|percent|note\s*\d+|notes?[^)]*|number|index)\s*\)",
        " ",
        s,
        flags=re.I,
    )
    s = s.replace("(", " ").replace(")", " ")
    return re.sub(r"\s+", " ", s).strip()

def norm_text(s):
    s = clean_label(s).lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def strip_brackets(text):
    text = re.sub(r"\s*[\(\[][^)\]]*[\)\]]", "", text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()

def parse_visible_num(cell_str):
    s = str(cell_str).strip()
    if not s or re.fullmatch(r"\[[^\]]+\]", s) or s in ("-", "..", ":", "n/a", "N/A"):
        return None
    cleaned = re.sub(r"\[[^\]]+\]", "", s).replace(",", "").replace("%", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None

def is_data_cell(cell_str):
    s = str(cell_str).strip()
    return parse_visible_num(s) is not None or bool(re.fullmatch(r"\[[a-zA-Z]\]", s))

def extract_year_keys(cell_text):
    s = re.sub(r"\[[^\]]*\]", " ", str(cell_text)).strip()
    if not s or len(s) > 65:
        return []
    m_fy = re.search(r"\b(19\d{2}|20\d{2})\s*(?:/|-|to)\s*(\d{2,4})\b", s, re.I)
    if m_fy:
        y1 = int(m_fy.group(1))
        y2_raw = m_fy.group(2)
        y2 = int(y2_raw) if len(y2_raw) == 4 else (y1 // 100) * 100 + int(y2_raw)
        if y2 < y1:
            y2 += 100
        return [f"{y1}/{str(y2)[-2:]}", str(y2)]
    yrs = re.findall(r"\b(19\d{2}|20\d{2})\b", s)
    return [yrs[-1]] if yrs else []

def is_units_row(row):
    non_empty = [clean_label(c).lower() for c in row if clean_label(c)]
    if not non_empty:
        return True
    unit_words = {"millions", "million", "thousands", "thousand", "number", "percent", "percentage", "index", "km", "miles"}
    return sum(1 for c in non_empty if c in unit_words) >= max(2, len(non_empty) // 2)

def parse_sheet(sname, grid):
    meta = " | ".join(" ".join(r) for r in grid[:8] if r and len([c for c in r if c]) <= 2)

    first_data_idx = None
    for i, r in enumerate(grid):
        if not r:
            continue
        yks = extract_year_keys(r[0]) or (extract_year_keys(r[1]) if len(r) > 1 and not is_data_cell(r[1]) else [])
        if yks and sum(1 for c in r[1:] if is_data_cell(c)) >= 2:
            first_data_idx = i
            break

    if first_data_idx is not None and first_data_idx > 0:
        header_idx = None
        for i in range(first_data_idx - 1, -1, -1):
            if len([c for c in grid[i] if c.strip()]) >= 3 and not is_units_row(grid[i]):
                header_idx = i
                break
        if header_idx is not None:
            headers = grid[header_idx]
            year_to_row = {}
            for r_idx in range(first_data_idx, len(grid)):
                r = grid[r_idx]
                if not r:
                    continue
                yks = extract_year_keys(r[0])
                if len(r) > 1 and not is_data_cell(r[1]):
                    yks = list(dict.fromkeys(yks + extract_year_keys(r[1])))
                if yks and sum(1 for c in r[1:] if is_data_cell(c)) >= 2:
                    for yk in yks:
                        year_to_row[yk] = r_idx
            if len(year_to_row) >= 2:
                series_names, series_values = [], {}
                for c_idx, h in enumerate(headers):
                    if c_idx == 0 or not h.strip():
                        continue
                    lbl = clean_label(h)
                    if not lbl or re.fullmatch(r"(year|financial year|period|date|notes?|quarter)", lbl, re.I):
                        continue
                    col_vals = {
                        yk: grid[r_idx][c_idx].strip()
                        for yk, r_idx in year_to_row.items()
                        if c_idx < len(grid[r_idx]) and grid[r_idx][c_idx].strip()
                    }
                    if any(parse_visible_num(v) is not None for v in col_vals.values()):
                        if lbl not in series_values:
                            series_names.append(lbl)
                            series_values[lbl] = col_vals
                if series_names:
                    return {
                        "sheet": sname,
                        "meta": meta,
                        "years": sorted({y for y in year_to_row if re.fullmatch(r"\d{4}", y)}),
                        "all_year_keys": set(year_to_row.keys()),
                        "series_names": series_names,
                        "series_values": series_values,
                    }
    return None

PARSED_SHEETS = {}
for sname, sgrid in ODS_SHEETS.items():
    if sname.lower() in ("cover_sheet", "cover", "notes", "contents"):
        continue
    parsed = parse_sheet(sname, sgrid)
    if parsed:
        PARSED_SHEETS[sname] = parsed

def select_sheet(question):
    q = question.lower()
    if "per head" in q or "per person" in q:
        for info in PARSED_SHEETS.values():
            if "per head" in info["meta"].lower() or info["sheet"].lower().endswith("b"):
                return info
    for name in PARSED_SHEETS:
        if name.lower() == "bus01a":
            return PARSED_SHEETS[name]
    for name in sorted(PARSED_SHEETS):
        if "bus01a" in name.lower():
            return PARSED_SHEETS[name]
    return next(iter(PARSED_SHEETS.values()))

def match_series(question, series_names):
    q_work = f" {norm_text(question)} "
    for pat, repl in [
        (r"\brest of england\b", "england outside london"),
        (r"\bengland excluding london\b", "england outside london"),
        (r"\boutside london\b", "england outside london"),
        (r"\bgb\b", "great britain"),
    ]:
        if re.search(pat, q_work) and repl not in q_work:
            q_work = re.sub(pat, repl, q_work)

    candidates = []
    for name in series_names:
        n = norm_text(name)
        if not n:
            continue
        forms = {n}
        if n.startswith("english "):
            forms.add(n[len("english "):])
        if n.endswith(" areas"):
            forms.add(n[:-len(" areas")])
        if "metropolitan" in n and "non metropolitan" not in n:
            forms.add("metropolitan")
        if "non metropolitan" in n:
            forms.add("non metropolitan")
        if "outside london" in n or "excluding london" in n or "rest of england" in n:
            forms.add("england outside london")
            forms.add("outside london")
            forms.add("rest of england")
        for f in forms:
            if len(f) >= 4:
                candidates.append((len(f), f, name))

    candidates.sort(key=lambda x: x[0], reverse=True)
    matched_pos, used = [], set()
    for _, phrase, orig in candidates:
        if orig in used:
            continue
        m = re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", q_work)
        if m:
            matched_pos.append((m.start(), orig))
            used.add(orig)
            q_work = q_work[:m.start()] + (" " * (m.end() - m.start())) + q_work[m.end():]
    matched_pos.sort(key=lambda x: x[0])
    return [name for _, name in matched_pos]

def extract_question_years(question, valid_keys):
    found = []
    for m in re.finditer(r"\b(19\d{2}|20\d{2})(?:\s*[/\-]\s*(\d{2,4}))?\b", question):
        y1 = int(m.group(1))
        if m.group(2):
            y2_raw = m.group(2)
            y2 = int(y2_raw) if len(y2_raw) == 4 else (y1 // 100) * 100 + int(y2_raw)
            if y2 < y1:
                y2 += 100
            fy = f"{y1}/{str(y2)[-2:]}"
            cand = fy if fy in valid_keys else (str(y2) if str(y2) in valid_keys else None)
        else:
            cand = m.group(1) if m.group(1) in valid_keys else None
        if cand and cand not in found:
            found.append(cand)
    return found

def year_sort_key(yk):
    m = re.findall(r"\d{4}", yk)
    if "/" in yk and m:
        y1 = int(m[0])
        y2 = (y1 // 100) * 100 + int(yk.split("/")[1])
        return y2 + 100 if y2 < y1 else y2
    return int(m[-1]) if m else 0

def parse_decimals(question):
    word_map = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    m = re.search(r"(\d+|one|two|three|four|five)\s+decimal\s+place", question.lower())
    return (int(m.group(1)) if m.group(1).isdigit() else word_map[m.group(1)]) if m else 2

def get_official_answer(question):
    tbl = select_sheet(question)
    q_low = question.lower()
    dec = parse_decimals(question)

    matched_series = match_series(question, tbl["series_names"])
    if not matched_series:
        return "Insufficient information: no matching geographic area was found in bus01.ods."

    found_years = extract_question_years(question, tbl["all_year_keys"])
    if len(found_years) == 1 and any(
        k in q_low for k in ("latest", "most recent", "closer", "recover", "since", "change", "compare", "compared", "current")
    ):
        valid_latest = [
            y for y in sorted(tbl["years"], key=year_sort_key, reverse=True)
            if all(parse_visible_num(tbl["series_values"][s].get(y, "")) is not None for s in matched_series)
        ]
        if valid_latest and valid_latest[0] != found_years[0]:
            found_years.append(valid_latest[0])

    if not found_years:
        found_years = [tbl["years"][-1]]

    years = sorted(found_years[:2], key=year_sort_key)

    if len(years) == 2:
        y_base, y_curr = years
        stats = []
        for sname in matched_series:
            raw_b = tbl["series_values"][sname].get(y_base, "")
            raw_c = tbl["series_values"][sname].get(y_curr, "")
            val_b, val_c = parse_visible_num(raw_b), parse_visible_num(raw_c)
            if val_b is None or val_c is None or val_b == 0:
                return f"Insufficient numeric data in bus01.ods for {sname}."
            pct_of_base = (val_c / val_b) * 100.0
            pct_change  = ((val_c - val_b) / val_b) * 100.0
            stats.append({
                "name": sname,
                "raw_b": raw_b,
                "raw_c": raw_c,
                "pct_of_base": pct_of_base,
                "pct_change": pct_change,
                "gap": abs(100.0 - pct_of_base),
            })

        if "closer" in q_low and ("percentage" in q_low or "percent" in q_low or "%" in q_low) and len(stats) == 2:
            closer = min(stats, key=lambda x: x["gap"])
            s1, s2 = stats[0], stats[1]
            p1, p2 = f"{s1['pct_of_base']:.{dec}f}%", f"{s2['pct_of_base']:.{dec}f}%"
            facts = (
                f"period=years ending March {y_base} and {y_curr}; "
                f"{s1['name']}={p1} of its {y_base} total; "
                f"{s2['name']}={p2} of its {y_base} total; "
                f"closer_to_{y_base}_total={closer['name']}"
            )
            prompt = (
                f"QUESTION: {question}\n"
                f"FACTS: {facts}\n"
                "Output ONLY the final concise 2-sentence answer using ONLY these facts. "
                "Do not include any raw numbers, headings, labels, parentheses, or brackets."
            )
            ans = strip_brackets(llm_call(prompt, max_new_tokens=110))
            if p1 not in ans or p2 not in ans or closer["name"].lower() not in ans.lower():
                if closer["name"] == s2["name"]:
                    return (
                        f"For the year ending March {y_curr}, {s1['name']}'s bus journeys were {p1} of its year-ending-March {y_base} total. "
                        f"{s2['name']} was at {p2}, so it was closer to its {y_base} total."
                    )
                return (
                    f"For the year ending March {y_curr}, {s1['name']}'s bus journeys were {p1} of its year-ending-March {y_base} total, "
                    f"while {s2['name']} was at {p2}, so {s1['name']} was closer to its {y_base} total."
                )
            return ans

        parts = [f"years={y_base} to {y_curr}"]
        for st in stats:
            parts.append(
                f"{st['name']}: {y_base}={st['raw_b']}, {y_curr}={st['raw_c']}, "
                f"pct_of_{y_base}={st['pct_of_base']:.{dec}f}%, pct_change={st['pct_change']:+.{dec}f}%"
            )
        if len(stats) >= 2:
            closer = min(stats, key=lambda x: x["gap"])
            parts.append(f"closer_to_{y_base}_total={closer['name']}")
        facts = " ; ".join(parts)
    else:
        y1 = years[0]
        parts = [f"year={y1}"]
        for sname in matched_series:
            parts.append(f"{sname}={tbl['series_values'][sname].get(y1, '')}")
        facts = " ; ".join(parts)

    prompt = (
        f"CONTEXT: {T6_CONTEXT}\n"
        f"QUESTION: {question}\n"
        f"FACTS: {facts}\n"
        f"Output ONLY the final concise 1-2 sentence answer using ONLY these facts, "
        f"reporting percentages and percentage-point changes to {dec} decimal places. "
        "Do not include any headings, labels, parentheses, or brackets."
    )
    return strip_brackets(llm_call(prompt, max_new_tokens=110))
while True:
    try:
        q = input("Ask a question: ").strip()
    except (KeyboardInterrupt, EOFError):
        break
    if not q or q.lower() in ("quit", "exit", "q"):
        break
    if q.lower() == "train":
        q = t6_row["Question"]
    print(f"\n{get_official_answer(q)}\n")
#this code has been chosen for training6