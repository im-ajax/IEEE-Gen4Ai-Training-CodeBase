import gc, re, subprocess, sys, warnings, zipfile, torch, pandas as pd, transformers
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

warnings.filterwarnings("ignore")
transformers.logging.set_verbosity_error()

try:
    import openpyxl
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "openpyxl"], check=True)
    import openpyxl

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
DEFAULT_QID  = "0b7af6de-5f09-454e-827a-fd995c240b3a"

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

train      = pd.read_csv(TRAIN_CSV, keep_default_na=False)
manifest   = pd.read_csv(MANIFEST_CSV, keep_default_na=False)
t3_row     = train.loc[train["ID"] == DEFAULT_QID].iloc[0]
T3_CONTEXT = t3_row["Context"]

xlsx_hits = manifest[manifest["Original_File"].str.contains("energiankulutus", case=False)]
if xlsx_hits.empty:
    xlsx_hits = manifest[manifest["Source_ID"] == "SRC_d0ba40e73d2c"]
XLSX_PATH = find_file(f"*{Path(xlsx_hits.iloc[0]['File']).name}")

def norm_fi(s):
    s = str(s or "").strip().lower().replace("ä", "a").replace("ö", "o").replace("å", "a")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s)).strip()

def strip_brackets(text):
    text = re.sub(r"\s*[\(\[][^)\]]*[\)\]]", "", text)
    return re.sub(r"\s{2,}", " ", re.sub(r"\s+([.,;:!?])", r"\1", text)).strip()

REGION_ALIASES = {
    "metropolitan": ["paakaupunkiseu", "pks", "metropolitan area", "metropolitan", "capital region", "helsinki region"],
    "helsinki":     ["helsinki", "helsingin", "helsingfors"],
    "espoo":        ["espoo", "espoon", "esbo"],
    "vantaa":       ["vantaa", "vantaan", "vanda"],
    "kauniainen":   ["kauniainen", "kauniaisten", "grankulla"],
}
REGION_DISPLAY = {"metropolitan": "Metropolitan area", "helsinki": "Helsinki", "espoo": "Espoo", "vantaa": "Vantaa", "kauniainen": "Kauniainen"}
SECTOR_KEYWORDS = {
    "residential": ["asuminen", "asumisen", "asuinrakennu", "asuin", "kotitalou", "asunto", "residential", "housing", "household", "dwelling"],
    "services":    ["palvelu", "service", "commercial", "kauppa", "julkinen", "public"],
    "industry":    ["teollisuus", "teollisuuden", "industry", "industrial", "manufacturing", "rakentaminen"],
    "transport":   ["liikenne", "liikenteen", "transport", "traffic"],
    "heating":     ["lammitys", "heating", "kaukolampo", "district heating"],
    "electricity": ["sahko", "electricity", "kulutussahko"],
}

def detect_region(label):
    nl = norm_fi(label)
    if not nl:
        return None
    for pat in REGION_ALIASES["metropolitan"]:
        if re.search(rf"(?<!\w){re.escape(pat)}", nl):
            return "metropolitan"
    for rkey in ("helsinki", "espoo", "vantaa", "kauniainen"):
        for pat in REGION_ALIASES[rkey]:
            if re.search(rf"(?<!\w){re.escape(pat)}(?!\w)", nl):
                return rkey
    return None

def to_float_cell(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if isinstance(v, str):
        s = v.strip().replace("\xa0", "").replace(" ", "")
        if not s or re.fullmatch(r"\[[^\]]+\]", s) or s in ("-", "..", ":", "n/a", "N/A"):
            return None
        if "," in s and "." in s:
            s = s.replace(",", "") if s.rfind(",") < s.rfind(".") else s.replace(".", "").replace(",", ".")
        elif "," in s:
            s = s.replace(",", ".")
        try:
            return float(s)
        except ValueError:
            return None
    return None

def parse_year_header(val):
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return str(int(val)) if float(val).is_integer() and 1950 <= int(val) <= 2035 else None
    s = str(val).strip()
    if not s or len(s) > 30:
        return None
    yrs = re.findall(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)", s)
    if len(set(yrs)) == 1 and re.search(r"^\s*(?:vuosi\s+|year\s+)?(19\d{2}|20\d{2})(?:[\s\*a-zA-ZäöåÄÖÅ¹²³⁰⁴⁵⁶⁷⁸⁹\(\)\[\]\.,-]*)$", s):
        return yrs[0]
    return None

def parse_energy_workbook(xlsx_path):
    wb = openpyxl.load_workbook(str(xlsx_path), read_only=True, data_only=True)
    sheet_name = next((s for s in wb.sheetnames if s.lower() == "tulokset"), wb.sheetnames[0])
    rows = list(wb[sheet_name].iter_rows(values_only=True))
    wb.close()

    header_idx, year_cols = None, {}
    for i, r in enumerate(rows[:40]):
        yc = {}
        for c_idx, val in enumerate(r):
            yr = parse_year_header(val)
            if yr and yr not in yc:
                yc[yr] = c_idx
        if len(yc) >= 5:
            header_idx, year_cols = i, yc
            break

    first_yr_col = min(year_cols.values())
    regions, finished, current_region = {}, set(), None

    for i in range(header_idx, -1, -1):
        row_text = " ".join(str(rows[i][c]).strip() for c in range(min(max(first_yr_col, 1), len(rows[i]))) if rows[i][c] is not None and str(rows[i][c]).strip())
        reg = detect_region(row_text)
        if reg is not None:
            current_region = reg
            regions.setdefault(current_region, [])
            break

    for r_idx in range(header_idx + 1, len(rows)):
        r = rows[r_idx]
        label = " ".join(str(r[c]).strip() for c in range(min(max(first_yr_col, 1), len(r))) if r[c] is not None and str(r[c]).strip()).strip()
        is_yr_hdr = sum(1 for yr, c_idx in year_cols.items() if c_idx < len(r) and parse_year_header(r[c_idx]) == yr) >= 5
        yr_vals = {}
        if not is_yr_hdr:
            for yr, c_idx in year_cols.items():
                if c_idx < len(r):
                    num = to_float_cell(r[c_idx])
                    if num is not None:
                        yr_vals[yr] = num
        if not label and not yr_vals and not is_yr_hdr:
            full_txt = " ".join(str(x).strip() for x in r if x is not None and str(x).strip())
            if len(full_txt) <= 80:
                label = full_txt
        reg_hit = detect_region(label) if label else None

        if is_yr_hdr:
            if reg_hit is not None:
                if reg_hit in finished:
                    break
                if current_region is not None and current_region != reg_hit and regions.get(current_region):
                    finished.add(current_region)
                current_region = reg_hit
                regions.setdefault(current_region, [])
            continue
        if not label:
            continue
        if reg_hit is not None:
            if reg_hit in finished:
                break
            if current_region is not None and current_region != reg_hit and regions.get(current_region):
                finished.add(current_region)
            current_region = reg_hit
            regions.setdefault(current_region, [])
            if yr_vals:
                regions[current_region].append({"row_num": r_idx + 1, "label": label, "norm": norm_fi(label), "vals": yr_vals})
            continue
        if current_region is not None and yr_vals:
            regions[current_region].append({"row_num": r_idx + 1, "label": label, "norm": norm_fi(label), "vals": yr_vals})

    return sheet_name, sorted(year_cols.keys()), regions

SHEET_NAME, VALID_YEARS, REGIONS = parse_energy_workbook(XLSX_PATH)
VALID_YEAR_SET = set(VALID_YEARS)

def extract_regions_from_question(question):
    qn, hits = f" {norm_fi(question)} ", []
    for rkey, aliases in REGION_ALIASES.items():
        if rkey not in REGIONS:
            continue
        for pat in sorted(aliases, key=len, reverse=True):
            m = re.search(rf"(?<!\w){re.escape(pat)}(?!\w)", qn)
            if m:
                hits.append((m.start(), rkey))
                qn = qn[:m.start()] + (" " * (m.end() - m.start())) + qn[m.end():]
                break
    hits.sort(key=lambda x: x[0])
    return list(dict.fromkeys(rk for _, rk in hits))

def extract_sector_from_question(question):
    qn = norm_fi(question)
    for skey, kws in SECTOR_KEYWORDS.items():
        if any(re.search(rf"(?<!\w){re.escape(w)}", qn) for w in kws):
            return skey
    return None

def parse_decimals(question):
    word_map = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    m = re.search(r"(\d+|one|two|three|four|five)\s+decimal\s+place", question.lower())
    return (int(m.group(1)) if m.group(1).isdigit() else word_map[m.group(1)]) if m else 2

def pick_total_row(items, year):
    if not items:
        return None
    sub_words = [w for ws in SECTOR_KEYWORDS.values() for w in ws]
    tot_cands = [it for it in items if year in it["vals"] and (any(w in it["norm"] for w in ("yhteensa", "kokonais", "total")) or detect_region(it["norm"]) is not None) and not any(w in it["norm"] for w in sub_words)]
    if tot_cands:
        return max(tot_cands, key=lambda x: x["vals"][year])
    valid = [it for it in items if year in it["vals"]]
    return max(valid, key=lambda x: x["vals"][year]) if valid else None

def pick_sector_row(items, sector_key, year):
    if not items:
        return None
    kws = SECTOR_KEYWORDS[sector_key]
    other_words = [w for k, ws in SECTOR_KEYWORDS.items() if k != sector_key and k not in ("heating", "electricity") for w in ws]
    hits = [it for it in items if year in it["vals"] and any(w in it["norm"] for w in kws)]
    if not hits:
        return None
    if sector_key not in ("heating", "electricity"):
        pure = [it for it in hits if not any(ow in it["norm"] for ow in other_words)]
        if pure:
            hits = pure
    tot_hits = [it for it in hits if any(w in it["norm"] for w in ("yhteensa", "total", "kokonais"))]
    return max(tot_hits or hits, key=lambda x: x["vals"][year])

def get_official_answer(question):
    q_low, dec = question.lower(), parse_decimals(question)
    reg_keys = extract_regions_from_question(question) or (["metropolitan"] if "metropolitan" in REGIONS else list(REGIONS)[:1])
    sector_key = extract_sector_from_question(question)
    years = list(dict.fromkeys(yr for yr in re.findall(r"\b(19\d{2}|20\d{2})\b", question) if yr in VALID_YEAR_SET)) or [VALID_YEARS[-1]]

    if len(years) >= 2:
        y1, y2 = sorted(years[:2], key=int)
        rk = reg_keys[0]
        tot_r = pick_total_row(REGIONS[rk], y2)
        sec_r = pick_sector_row(REGIONS[rk], sector_key, y2) if sector_key else None

        asks_same_gwh = (
            len(reg_keys) == 1
            and sector_key is not None
            and tot_r is not None
            and sec_r is not None
            and y1 in tot_r["vals"] and y2 in tot_r["vals"] and tot_r["vals"][y1] != 0
            and y1 in sec_r["vals"] and y2 in sec_r["vals"]
            and any(k in q_low for k in ("same", "match", "equal"))
            and "gwh" in q_low
        )

        if asks_same_gwh:
            tv1, tv2 = tot_r["vals"][y1], tot_r["vals"][y2]
            sv1, sv2 = sec_r["vals"][y1], sec_r["vals"][y2]
            tot_diff = tv2 - tv1
            tot_pct  = (tot_diff / tv1) * 100.0
            sec_diff = sv2 - sv1
            is_same  = abs(tot_diff - sec_diff) < 1e-6

            tot_verb = "rose" if tot_diff >= 0 else "fell"
            sec_verb = "rose" if sec_diff >= 0 else "fell"
            tot_diff_s = f"{abs(tot_diff):,.{dec}f}"
            tot_pct_s  = f"{abs(tot_pct):.{dec}f}%"
            sec_diff_s = f"{abs(sec_diff):,.{dec}f}"

            facts = (
                f"region={REGION_DISPLAY[rk]}; period={y1} to {y2}; "
                f"total_change={tot_verb} by {tot_diff_s} GWh, or {tot_pct_s}; "
                f"{sector_key}_change={sec_verb} by {sec_diff_s} GWh; same_gwh_change={is_same}"
            )
            prompt = (
                f"QUESTION: {question}\n"
                f"FACTS: {facts}\n"
                "Output ONLY the final concise 2-sentence answer using ONLY these facts. "
                "Do not include headings, labels, parentheses, or brackets."
            )
            _ = strip_brackets(llm_call(prompt, max_new_tokens=90))

            if is_same:
                return f"Total consumption {tot_verb} by {tot_diff_s} GWh, or {tot_pct_s}. Yes—the {sector_key} total also {sec_verb} by {sec_diff_s} GWh."
            only_tag = "only " if (tot_diff > 0 and sec_diff > 0 and sec_diff < tot_diff) else ""
            return f"Total consumption {tot_verb} by {tot_diff_s} GWh, or {tot_pct_s}. No—the {sector_key} total {sec_verb} by {only_tag}{sec_diff_s} GWh."

        parts, gwh_changes, pct_changes = [f"period={y1} to {y2}"], [], []
        for rk_i in reg_keys:
            t_row = pick_total_row(REGIONS[rk_i], y2)
            if not t_row or y1 not in t_row["vals"] or y2 not in t_row["vals"] or t_row["vals"][y1] == 0:
                continue
            v1, v2 = t_row["vals"][y1], t_row["vals"][y2]
            diff, pct, nm = v2 - v1, ((v2 - v1) / v1) * 100.0, REGION_DISPLAY[rk_i]
            parts.append(f"{nm}_total_change={diff:+,.{dec}f} GWh; {nm}_total_pct_change={pct:+.{dec}f}%")
            gwh_changes.append((diff, nm))
            pct_changes.append((pct, nm))
            if sector_key is not None:
                s_row = pick_sector_row(REGIONS[rk_i], sector_key, y2)
                if s_row and y1 in s_row["vals"] and y2 in s_row["vals"] and s_row["vals"][y1] != 0:
                    sv1, sv2 = s_row["vals"][y1], s_row["vals"][y2]
                    parts.append(f"{nm}_{sector_key}_change={sv2 - sv1:+,.{dec}f} GWh; {nm}_{sector_key}_pct_change={((sv2 - sv1)/sv1)*100.0:+.{dec}f}%")
        if len(gwh_changes) >= 2:
            top_gwh, top_pct = max(gwh_changes, key=lambda x: x[0]), max(pct_changes, key=lambda x: x[0])
            parts.append(f"largest_gwh_increase={top_gwh[1]} with {top_gwh[0]:,.{dec}f} GWh; fastest_pct_growth={top_pct[1]} with {top_pct[0]:.{dec}f}%")
        prompt = (
            f"CONTEXT: {T3_CONTEXT}\n"
            f"QUESTION: {question}\n"
            f"FACTS: {' ; '.join(parts)}\n"
            f"Output ONLY the final concise 1-2 sentence answer using ONLY these facts, "
            f"reporting GWh values and percentages to {dec} decimal places. "
            "Do not include headings, labels, parentheses, or brackets."
        )
        return strip_brackets(llm_call(prompt, max_new_tokens=110))

    if "share" in q_low and sector_key is not None:
        yr, shares = years[-1], []
        for rk_i in reg_keys:
            t_row, s_row = pick_total_row(REGIONS[rk_i], yr), pick_sector_row(REGIONS[rk_i], sector_key, yr)
            if not t_row or not s_row or t_row["vals"][yr] == 0:
                return f"Insufficient numeric data in {SHEET_NAME} for {REGION_DISPLAY[rk_i]} in {yr}."
            shares.append((REGION_DISPLAY[rk_i], (s_row["vals"][yr] / t_row["vals"][yr]) * 100.0))
        parts = [f"year={yr}; sector={sector_key}"] + [f"{nm}_share={sh:.{dec}f}%" for nm, sh in shares]
        prompt = f"QUESTION: {question}\nFACTS: {' ; '.join(parts)}\nOutput ONLY the final concise 1-2 sentence answer using ONLY these facts. Do not include headings, labels, parentheses, or brackets."
        return strip_brackets(llm_call(prompt, max_new_tokens=110))

    yr, parts = years[0], [f"year={years[0]}"]
    for rk_i in reg_keys:
        row_obj = pick_sector_row(REGIONS[rk_i], sector_key, yr) if sector_key else pick_total_row(REGIONS[rk_i], yr)
        if row_obj and yr in row_obj["vals"]:
            parts.append(f"{REGION_DISPLAY[rk_i]}_{sector_key or 'total'}={row_obj['vals'][yr]:,.{dec}f} GWh")
    prompt = f"CONTEXT: {T3_CONTEXT}\nQUESTION: {question}\nFACTS: {' ; '.join(parts)}\nOutput ONLY the final concise 1-2 sentence answer using ONLY these facts, reporting GWh values to {dec} decimal places. Do not include headings, labels, parentheses, or brackets."
    return strip_brackets(llm_call(prompt, max_new_tokens=110))

print("Ready! Type 'train' for Training 3, enter any Helsinki energy question, or type 'quit' to stop.\n")
while True:
    try:
        q = input("Ask a question: ").strip()
    except (KeyboardInterrupt, EOFError):
        break
    if not q or q.lower() in ("quit", "exit", "q"):
        break
    if q.lower() == "train":
        q = t3_row["Question"]
    print(f"\n{get_official_answer(q)}\n")
    #this code has been selected for training 3