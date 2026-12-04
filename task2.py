import ast, gc, re, zipfile, torch, pandas as pd, transformers
import xml.etree.ElementTree as ET
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

transformers.logging.set_verbosity_error()

# Auto-detect Kaggle vs. local Windows setup (C:\Users\sania\Downloads\modelTraining\Archive)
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
DEFAULT_QID  = "0840316b-4488-43bb-9a16-de9ffa445d7c"

# 1. Load model only if Qwen2.5-3B-Instruct isn't already in memory
if "mdl" not in globals() or getattr(mdl.config, "_name_or_path", "") != MODEL_ID:
    for var in ("mdl", "model", "base", "base_model"):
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

def llm_call(prompt, max_new_tokens=90):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(mdl.device)
    with torch.no_grad():
        out = mdl.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip(), len(new_tokens)

# 2. Zero-dependency ODS reader (exact visibly formatted text + A1 cell coords)
NS = {
    "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    "text":  "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
}

def col_letter(idx):
    s = ""
    idx += 1
    while idx:
        idx, rem = divmod(idx - 1, 26)
        s = chr(65 + rem) + s
    return s

def read_ods_visible(ods_path):
    sheets = {}
    with zipfile.ZipFile(ods_path) as z:
        root = ET.fromstring(z.read("content.xml"))
    for tbl in root.findall(".//table:table", NS):
        name = tbl.attrib.get(f"{{{NS['table']}}}name", "Sheet")
        grid = []
        for tr in tbl.findall("table:table-row", NS):
            row_rep = int(tr.attrib.get(f"{{{NS['table']}}}number-rows-repeated", 1))
            if row_rep > 100:
                continue
            vals = []
            for tc in tr.findall("table:table-cell", NS):
                col_rep = int(tc.attrib.get(f"{{{NS['table']}}}number-columns-repeated", 1))
                text = " ".join("".join(p.itertext()).strip() for p in tc.findall("text:p", NS)).strip()
                if col_rep > 50 and not text:
                    continue
                vals.extend([text] * min(col_rep, 50))
            for _ in range(row_rep):
                grid.append(vals)
        sheets[name] = grid
    return sheets

# 3. Resolve bus04ii.ods from SourceManifest & parse structure dynamically
train    = pd.read_csv(TRAIN_CSV)
manifest = pd.read_csv(MANIFEST_CSV)
bus04_row = manifest[manifest["File"].str.contains("bus04ii.ods", case=False)].iloc[0]
BUS04_SRC_ID = bus04_row["Source_ID"]
BUS04_PATH   = find_file(f"*{Path(bus04_row['File']).name}")

ods = read_ods_visible(BUS04_PATH)
SHEET_NAME = "BUS04aii"
sheet = ods[SHEET_NAME]
notes_sheet = ods.get("Notes", [])

legend_row_idx, legend_text = None, ""
header_row_idx, headers = None, []
year_to_row = {}

for idx, vals in enumerate(sheet, start=1):
    joined = " ".join(v for v in vals if v)
    if "[z]" in joined and "not applicable" in joined.lower() and legend_row_idx is None:
        legend_row_idx, legend_text = idx, joined
    if "london" in joined.lower() and "england" in joined.lower() and header_row_idx is None:
        header_row_idx, headers = idx, vals
    if vals and re.fullmatch(r"\d{4}", vals[0].strip()):
        year_to_row[vals[0].strip()] = idx

notes_map = {}
for vals in notes_sheet:
    if len(vals) >= 2 and re.fullmatch(r"\d+", vals[0].strip()):
        notes_map[vals[0].strip()] = vals[1].strip()

def find_matching_cols(question):
    q = question.lower()
    col_hits = []
    for c_idx, h in enumerate(headers):
        hl = h.lower()
        if not hl or c_idx == 0:
            continue
        if "non-metropolitan" in q and "non-metropolitan" in hl:
            col_hits.append((c_idx, h))
        elif re.search(r"(?<!non-)metropolitan", q) and "metropolitan" in hl and "non-metropolitan" not in hl:
            col_hits.append((c_idx, h))
        elif "london" in q and "london" in hl and "outside" not in hl:
            col_hits.append((c_idx, h))
        elif "scotland" in q and "scotland" in hl:
            col_hits.append((c_idx, h))
        elif "wales" in q and "wales" in hl:
            col_hits.append((c_idx, h))
        elif "great britain" in q and "great britain" in hl:
            col_hits.append((c_idx, h))
    england_col = next(
        (i for i, h in enumerate(headers) if h.lower().startswith("england") and "outside" not in h.lower()),
        None
    )
    return col_hits, england_col

def parse_visible_num(cell_str):
    try:
        return float(cell_str.replace(",", "").strip())
    except ValueError:
        return None

def answer_bus04(question, qid=DEFAULT_QID):
    years = [y for y in dict.fromkeys(re.findall(r"\b(20\d{2})\b", question)) if y in year_to_row]
    col_hits, england_col = find_matching_cols(question)

    if not years or not col_hits:
        return qid, "Insufficient information: specify a valid year (2005–2025) and area (e.g., metropolitan, non-metropolitan, London).", [], 0, 0

    year = years[0]
    r_idx = year_to_row[year]
    row_vals = sheet[r_idx - 1]

    cell_records, has_z = [], False
    for c_idx, h in col_hits:
        raw_val = row_vals[c_idx] if c_idx < len(row_vals) else ""
        coord = f"{col_letter(c_idx)}{r_idx}"
        if "[z]" in raw_val:
            has_z = True
        cell_records.append((coord, h, raw_val, parse_visible_num(raw_val)))

    relevant_notes = [
        (num, txt) for num, txt in notes_map.items()
        if year in txt or ("metropolitan" in question.lower() and "metropolitan" in txt.lower() and "split" in txt.lower())
    ]

    evidence = []
    if has_z:
        coords = [c[0] for c in cell_records]
        coord_span = f"{coords[0]}:{coords[-1]}" if len(coords) > 1 else coords[0]
        facts = (
            f"file=bus04ii.ods; sheet={SHEET_NAME}; year_ending_march={year}; "
            f"cells={[(c[0], c[1], c[2]) for c in cell_records]}; "
            f"shorthand_legend_row_{legend_row_idx}={legend_text}; "
            f"relevant_notes={relevant_notes}; "
            f"is_z_zero=False ([z] means not applicable, not a measured zero); "
            f"can_publish_zero_share=False"
        )
        evidence.append(f"- {BUS04_SRC_ID} | bus04ii.ods, {SHEET_NAME} row {legend_row_idx} | Shorthand defines [z] = not applicable")
        evidence.append(f"- {BUS04_SRC_ID} | bus04ii.ods, {SHEET_NAME} cells {coord_span} | Year ending March {year} entries are [z] (not applicable)")
        for num, txt in relevant_notes:
            evidence.append(f"- {BUS04_SRC_ID} | bus04ii.ods, Notes, note {num} | {txt}")
        must_contain = ["[z]", "not applicable"]
    else:
        eng_coord = f"{col_letter(england_col)}{r_idx}" if england_col is not None else None
        eng_raw = row_vals[england_col] if england_col is not None and england_col < len(row_vals) else ""
        eng_num = parse_visible_num(eng_raw)

        computed, must_contain = [], []
        for coord, h, raw_val, num_val in cell_records:
            if num_val is not None and eng_num and "share" in question.lower():
                pct = f"{(num_val / eng_num) * 100:.2f}%"
                computed.append(f"{h}={raw_val} ({pct} of England total {eng_raw})")
                must_contain.append(pct)
            else:
                computed.append(f"{h}={raw_val}")
                must_contain.append(raw_val)
            evidence.append(f"- {BUS04_SRC_ID} | bus04ii.ods, {SHEET_NAME} cell {coord} | {h} ({year}) = {raw_val}")
        if "share" in question.lower() and eng_coord:
            evidence.append(f"- {BUS04_SRC_ID} | bus04ii.ods, {SHEET_NAME} cell {eng_coord} | England total ({year}) = {eng_raw}")

        facts = (
            f"file=bus04ii.ods; sheet={SHEET_NAME}; year_ending_march={year}; "
            f"computed_values={computed}; visibly_formatted_numbers_used=True"
        )

    write_prompt = (
        f"QUESTION: {question}\n"
        f"FACTS (verified by Python): {facts}\n"
        "Rules:\n"
        "1. If the question is Yes/No, start directly with 'Yes.' or 'No.'.\n"
        "2. If [z] is present, explicitly state that [z] means not applicable, not a measured zero.\n"
        "3. State clearly what the workbook supports in 2 short, crisp sentences using ONLY the verified facts."
    )
    ans, tok = llm_call(write_prompt, max_new_tokens=90)

    for item in must_contain:
        if item.lower() not in ans.lower():
            ans += f" (Verified: {item})"

    return qid, ans, evidence, 1, tok

# 4. Run non-interactively so Kaggle "Save & Run All" never hangs on input()
test_questions = [
    train.loc[train["ID"] == DEFAULT_QID, "Question"].iloc[0],
    "What was the metropolitan share of operating revenue in England in 2020?",
]

print(f"Loaded bus04ii.ods from: {BUS04_PATH}\n" + "=" * 60)
for q in test_questions:
    print("QUESTION:", q)
    qid, ans, ev, calls, tok = answer_bus04(q, DEFAULT_QID)
    print(f"\n## {qid}\n\n{ans}\n")
    if ev:
        print("### Evidence\n" + "\n".join(ev))
    print(f"\n[Calls: {calls}/15 | Tokens: {tok}/12000]\n" + "-" * 60)