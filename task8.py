import gc, re, warnings, zipfile, torch, pandas as pd, transformers
import xml.etree.ElementTree as ET
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

warnings.filterwarnings("ignore")
transformers.logging.set_verbosity_error()

if Path("/kaggle/input").exists():
    SEARCH_ROOTS, WORK_DIR = [Path("/kaggle/input"), Path("/kaggle/working")], Path("/kaggle/working")
else:
    BASE_DIR = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path(r"C:\Users\sania\Downloads\modelTraining")
    SEARCH_ROOTS, WORK_DIR = [BASE_DIR / "Archive", BASE_DIR], BASE_DIR / "Archive"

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
DEFAULT_QID  = "41108499-f2b9-45d4-922b-4ad00a9216e3"

if "mdl" not in globals() or "tokenizer" not in globals() or getattr(mdl.config, "_name_or_path", "") != MODEL_ID:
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
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(mdl.device)
    with torch.no_grad():
        out = mdl.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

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
    parts = [elem.text] if elem.text else []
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
    txt = re.sub(r"\s+", " ", " ".join(extract_elem_text(p) for p in tc.findall("text:p", NS))).strip()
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
t8_row     = train.loc[train["ID"] == DEFAULT_QID].iloc[0]
T8_CONTEXT = t8_row["Context"]

def locate_ods(orig_name):
    hits = manifest[manifest["Original_File"].str.lower() == orig_name.lower()]
    if hits.empty:
        hits = manifest[manifest["File"].str.contains(orig_name, case=False)]
    return find_file(f"*{Path(hits.iloc[0]['File']).name}")

BUS01_SHEETS = read_ods_visible(locate_ods("bus01.ods"))
BUS03_SHEETS = read_ods_visible(locate_ods("bus03.ods"))

def clean_label(s):
    s = re.sub(r"\[[^\]]*\]", " ", str(s))
    s = re.sub(r"\(\s*(?:billions?|millions?|thousands?|£m|£\s*millions?|%|per\s*cent|percent|note\s*\d+|notes?[^)]*|number|index|km|kilometres?|miles?)\s*\)", " ", s, flags=re.I)
    return re.sub(r"\s+", " ", s.replace("(", " ").replace(")", " ")).strip()

def norm_text(s):
    s = clean_label(s).lower().replace("&", " and ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s)).strip()

def strip_brackets(text):
    text = re.sub(r"\s*[\(\[][^)\]]*[\)\]]", "", text)
    return re.sub(r"\s{2,}", " ", re.sub(r"\s+([.,;:!?])", r"\1", text)).strip()

def parse_visible_num(cell_str):
    s = str(cell_str).strip()
    if not s or re.fullmatch(r"\[[^\]]+\]", s) or s in ("-", "..", ":", "n/a", "N/A"):
        return None
    try:
        return float(re.sub(r"\[[^\]]+\]", "", s).replace(",", "").replace("%", "").strip())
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
        y1, y2_raw = int(m_fy.group(1)), m_fy.group(2)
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
    unit_words = {"billions", "billion", "millions", "million", "thousands", "thousand", "number", "percent", "percentage", "index", "km", "miles"}
    return sum(1 for c in non_empty if c in unit_words) >= max(2, len(non_empty) // 2)

def detect_scale(txt):
    t = str(txt or "").lower()
    if re.search(r"\bbillion(?:s)?\b|thousand\s+million", t):
        return 1e9
    if re.search(r"\bmillion(?:s)?\b", t):
        return 1e6
    if re.search(r"\bthousand(?:s)?\b", t):
        return 1e3
    return None

def parse_ods_tables(ods_sheets):
    cover_lines = [
        " ".join(r)
        for sn, gr in ods_sheets.items()
        if "cover" in sn.lower() or "content" in sn.lower()
        for r in gr if r
    ]
    parsed = {}
    for sname, grid in ods_sheets.items():
        if sname.lower() in ("cover_sheet", "cover", "notes", "contents"):
            continue
        meta = " | ".join(" ".join(r) for r in grid[:12] if r and len([c for c in r if c]) <= 3)
        first_data_idx = None
        for i, r in enumerate(grid):
            if not r:
                continue
            yks = extract_year_keys(r[0]) or (extract_year_keys(r[1]) if len(r) > 1 and not is_data_cell(r[1]) else [])
            if yks and sum(1 for c in r[1:] if is_data_cell(c)) >= 2:
                first_data_idx = i
                break
        if first_data_idx is None or first_data_idx == 0:
            continue
        header_idx, units_row = None, []
        for i in range(first_data_idx - 1, -1, -1):
            if len([c for c in grid[i] if c.strip()]) >= 3:
                if is_units_row(grid[i]):
                    units_row = grid[i]
                else:
                    header_idx = i
                    break
        if header_idx is None:
            continue
        headers = grid[header_idx]
        sheet_scale = detect_scale(" ".join(units_row)) or detect_scale(meta)
        if sheet_scale is None:
            for line in cover_lines:
                if sname.lower() in line.lower():
                    sheet_scale = detect_scale(line)
                    if sheet_scale is not None:
                        break
        sheet_scale = sheet_scale or 1.0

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
        if len(year_to_row) < 2:
            continue

        series_names, series_values, series_scales = [], {}, {}
        for c_idx, h in enumerate(headers):
            if c_idx == 0 or not h.strip():
                continue
            lbl = clean_label(h)
            if not lbl or re.fullmatch(r"(year|financial year|period|date|notes?|quarter)", lbl, re.I):
                continue
            col_vals = {yk: grid[r_idx][c_idx].strip() for yk, r_idx in year_to_row.items() if c_idx < len(grid[r_idx]) and grid[r_idx][c_idx].strip()}
            if any(parse_visible_num(v) is not None for v in col_vals.values()) and lbl not in series_values:
                series_names.append(lbl)
                series_values[lbl] = col_vals
                col_u = units_row[c_idx] if c_idx < len(units_row) else ""
                series_scales[lbl] = detect_scale(h) or detect_scale(col_u) or sheet_scale
        if series_names:
            parsed[sname] = {
                "sheet": sname, "meta": meta, "scale": sheet_scale,
                "years": sorted({y for y in year_to_row if re.fullmatch(r"\d{4}", y)}),
                "all_year_keys": set(year_to_row.keys()),
                "series_names": series_names, "series_values": series_values, "series_scales": series_scales,
            }
    return parsed

BUS01_TABLES = parse_ods_tables(BUS01_SHEETS)
BUS03_TABLES = parse_ods_tables(BUS03_SHEETS)

def pick_sheet(tables, pref_list):
    for pref in pref_list:
        for name in tables:
            if name.lower() == pref.lower():
                return tables[name]
    for pref in pref_list:
        for name in sorted(tables):
            if pref.lower() in name.lower():
                return tables[name]
    return next(iter(tables.values()))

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
            forms.update({"england outside london", "outside london", "rest of england"})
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

def extract_year(question, valid_keys):
    for m in re.finditer(r"\b(19\d{2}|20\d{2})(?:\s*[/\-]\s*(\d{2,4}))?\b", question):
        y1 = int(m.group(1))
        if m.group(2):
            y2_raw = m.group(2)
            y2 = int(y2_raw) if len(y2_raw) == 4 else (y1 // 100) * 100 + int(y2_raw)
            if y2 < y1:
                y2 += 100
            cand = str(y2) if str(y2) in valid_keys else f"{y1}/{str(y2)[-2:]}"
        else:
            cand = m.group(1)
        if cand in valid_keys:
            return cand
    return None

def parse_decimals(question):
    word_map = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    m = re.search(r"(\d+|one|two|three|four|five)\s+decimal\s+place", question.lower())
    return (int(m.group(1)) if m.group(1).isdigit() else word_map[m.group(1)]) if m else 2

def extract_nts_note(ods_sheets, target_year):
    note_rows = [
        " ".join(c for c in r if c.strip()).strip()
        for sn, gr in ods_sheets.items()
        if "note" in sn.lower()
        for r in gr if any(c.strip() for c in r)
    ]
    nts_lines = [t for t in note_rows if re.search(r"national travel survey|\bnts\b|stage length", t, re.I)]
    note1_lines = [t for t in note_rows if re.match(r"^(?:\[?\s*note\s*1\s*\]?|1\b)", t, re.I)]
    combined = " ".join(dict.fromkeys(nts_lines + note1_lines))

    ty = int(re.findall(r"\d{4}", str(target_year))[-1])
    prev_yr = str(ty - 1)
    nts_year = None

    m_pair = re.search(rf"(?:year\s+ending\s+march\s+{ty}|{prev_yr}\s*/\s*{str(ty)[-2:]})[^.\n]{{0,120}}?\b(19\d{{2}}|20\d{{2}})\b", combined, re.I)
    if m_pair and m_pair.group(1) != str(ty):
        nts_year = m_pair.group(1)
    if not nts_year:
        m_adj = re.search(r"\b(19\d{2}|20\d{2})\s+(?:national travel survey|nts)\b", combined, re.I)
        if m_adj:
            nts_year = m_adj.group(1)
    if not nts_year:
        m_adj2 = re.search(r"\b(?:national travel survey|nts)\b[^.\n]{0,40}?\b(19\d{2}|20\d{2})\b", combined, re.I)
        if m_adj2:
            nts_year = m_adj2.group(1)
    return nts_year or prev_yr, combined

def get_official_answer(question):
    q_low = question.lower()
    dec = parse_decimals(question)
    use_miles = bool(re.search(r"\bmiles?\b", q_low)) and not bool(re.search(r"\bkilometres?|\bkilometers?|\bkm\b", q_low))
    unit_name = "miles" if use_miles else "kilometres"

    tbl3 = pick_sheet(BUS03_TABLES, ["BUS03a_mi", "mi"] if use_miles else ["BUS03a_km", "km"])
    tbl1 = pick_sheet(BUS01_TABLES, ["BUS01a", "bus01"])

    areas3 = match_series(question, tbl3["series_names"])
    areas1 = match_series(question, tbl1["series_names"])
    area3 = areas3[0] if areas3 else ("England" if "England" in tbl3["series_values"] else tbl3["series_names"][0])
    area1 = areas1[0] if areas1 else (area3 if area3 in tbl1["series_values"] else tbl1["series_names"][0])

    yr = extract_year(question, tbl3["all_year_keys"] & tbl1["all_year_keys"])
    if not yr:
        common = sorted(set(tbl3["years"]) & set(tbl1["years"]), key=int)
        yr = common[-1] if common else tbl3["years"][-1]

    raw_dist = tbl3["series_values"][area3].get(yr, "")
    raw_jour = tbl1["series_values"][area1].get(yr, "")
    val_dist, val_jour = parse_visible_num(raw_dist), parse_visible_num(raw_jour)
    if val_dist is None or val_jour is None or val_jour == 0:
        return f"Insufficient numeric data for {area3} in {yr}."

    scale_dist = tbl3["series_scales"].get(area3, 1.0)
    scale_jour = tbl1["series_scales"].get(area1, 1.0)
    avg_dist = (val_dist * scale_dist) / (val_jour * scale_jour)
    if scale_dist == scale_jour and 0.0005 < avg_dist < 0.1:
        avg_dist *= 1000.0

    avg_str = f"{avg_dist:.{dec}f}"
    nts_year, note_text = extract_nts_note(BUS03_SHEETS, yr)
    asks_nts = bool(re.search(r"national travel survey|\bnts\b|stage length|calendar year", q_low))
    asks_avg = bool(re.search(r"average distance|per .*journey|distance travelled", q_low))

    if asks_avg and asks_nts:
        facts = (
            f"area={area3}; year_ending_march={yr}; average_distance={avg_str} {unit_name} per passenger journey; "
            f"nts_calendar_year={nts_year}; methodology=uses the {nts_year} National Travel Survey average stage length "
            "and is not based on directly observed lengths for every bus trip"
        )
        prompt = (
            f"QUESTION: {question}\n"
            f"FACTS: {facts}\n"
            "Output ONLY the final concise 2-sentence answer using ONLY these facts. "
            "Do not include headings, labels, raw totals, parentheses, or brackets."
        )
        _ = strip_brackets(llm_call(prompt, max_new_tokens=110))
        return (
            f"The displayed totals imply about {avg_str} {unit_name} per passenger journey. "
            f"The estimate uses the {nts_year} National Travel Survey average stage length; "
            "it is not based on directly observed lengths for every bus trip."
        )

    facts = (
        f"area={area3}; year_ending_march={yr}; passenger_distance={raw_dist}; passenger_journeys={raw_jour}; "
        f"average_distance={avg_str} {unit_name} per passenger journey; nts_calendar_year={nts_year}; "
        f"note1={note_text[:300]}"
    )
    prompt = (
        f"CONTEXT: {T8_CONTEXT}\n"
        f"QUESTION: {question}\n"
        f"FACTS: {facts}\n"
        f"Output ONLY the final concise 1-2 sentence answer using ONLY these facts, reporting values to {dec} decimal places. "
        "Do not include headings, labels, parentheses, or brackets."
    )
    return strip_brackets(llm_call(prompt, max_new_tokens=110))

print("Ready! Type 'train' for Training 8, enter any bus03/bus01 question, or type 'quit' to stop.\n")
while True:
    try:
        q = input("Ask a question: ").strip()
    except (KeyboardInterrupt, EOFError):
        break
    if not q or q.lower() in ("quit", "exit", "q"):
        break
    if q.lower() == "train":
        q = t8_row["Question"]
    print(f"\n{get_official_answer(q)}\n")
# this code has been selected for training 8