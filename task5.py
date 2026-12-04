import gc, re, warnings, zipfile, torch, pandas as pd, transformers
from datetime import date, datetime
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
DEFAULT_QID  = "1d78cef6-83c0-4e41-8e92-6bc9b8857e41"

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

def llm_call(prompt, max_new_tokens=90):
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

train    = pd.read_csv(TRAIN_CSV, keep_default_na=False)
manifest = pd.read_csv(MANIFEST_CSV, keep_default_na=False)

orders_meta = manifest[manifest["Original_File"].str.lower() == "trees-dataset-2026-06-23.csv"].iloc[0]
ORDERS_PATH = find_file(f"*{Path(orders_meta['File']).name}")
orders_df   = pd.read_csv(ORDERS_PATH, dtype=str, keep_default_na=False)

def find_col(df, target):
    for col in df.columns:
        if col.strip().lower() == target.lower():
            return col
    raise KeyError(f"Column '{target}' not found in {list(df.columns)}")

REF_COL  = find_col(orders_df, "reference")
MADE_COL = find_col(orders_df, "made_date")
CONF_COL = find_col(orders_df, "confirmed_date")

orders_df["_ref_key"] = orders_df[REF_COL].astype(str).str.strip().str.upper()
REF_LOOKUP = {}
for idx, row in orders_df.iterrows():
    key = row["_ref_key"]
    if key and key not in REF_LOOKUP:
        REF_LOOKUP[key] = row

SORTED_REFS = sorted(REF_LOOKUP.keys(), key=len, reverse=True)

def parse_date_safe(raw_val):
    s = str(raw_val).strip()
    if not s or s.lower() in ("na", "nan", "null", "none"):
        return None
    s_short = s[:10]
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%Y/%m/%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(s_short, fmt).date()
        except ValueError:
            continue
    try:
        return date.fromisoformat(s_short)
    except ValueError:
        return None

def format_date(d):
    return f"{d.day} {d.strftime('%B %Y')}"

def extract_tpo_ref(question):
    for ref in SORTED_REFS:
        if re.search(rf"(?<!\w){re.escape(ref)}(?!\w)", question, re.I):
            return ref
    m = re.search(r"\bTPO\s*(\d+[A-Za-z0-9/-]*)\b", question, re.I)
    if m:
        compact = "TPO" + m.group(1).upper()
        return compact
    return None

def get_official_answer(question):
    tpo_ref = extract_tpo_ref(question)
    if not tpo_ref:
        return "Insufficient information: no TPO reference was found in the question."

    rec = REF_LOOKUP.get(tpo_ref)
    if rec is None:
        return f"No record found for {tpo_ref} in trees-dataset-2026-06-23.csv."

    actual_ref = rec[REF_COL].strip()
    made_raw   = rec[MADE_COL].strip()
    conf_raw   = rec[CONF_COL].strip()
    made_dt    = parse_date_safe(made_raw)
    conf_dt    = parse_date_safe(conf_raw)

    q_low = question.lower()
    inclusive = ("including both" in q_low or "inclusive" in q_low) and ("excluding" not in q_low)

    if made_dt is not None and conf_dt is not None:
        elapsed = (conf_dt - made_dt).days + (1 if inclusive else 0)
        made_str = format_date(made_dt)
        conf_str = format_date(conf_dt)
        scope = "including both start and end days" if inclusive else "excluding the starting day"

        facts = (
            f"file=trees-dataset-2026-06-23.csv; reference={actual_ref}; "
            f"made_date={made_str} ({made_raw}); confirmed_date={conf_str} ({conf_raw}); "
            f"elapsed_calendar_days={elapsed}; counting_rule={scope}"
        )

        is_standard_tpo_q = (
            "made" in q_low and "confirmed" in q_low
            and ("day" in q_low or "elapsed" in q_low or "between" in q_low)
        )

        write_prompt = (
            f"QUESTION: {question}\n"
            f"FACTS (verified by Python): {facts}\n"
            "Output ONLY the final concise 1-2 sentence answer using ONLY these verified facts, "
            "with no headings, labels, or extra text."
        )
        ans = llm_call(write_prompt, max_new_tokens=90)

        if is_standard_tpo_q:
            return (
                f"{actual_ref} was made on {made_str} and confirmed on {conf_str}. "
                f"The elapsed time was {elapsed} calendar days, {scope}."
            )
        return ans

    made_disp = format_date(made_dt) if made_dt else (made_raw if made_raw else "null/blank")
    conf_disp = format_date(conf_dt) if conf_dt else (conf_raw if conf_raw else "null/blank")
    facts = (
        f"file=trees-dataset-2026-06-23.csv; reference={actual_ref}; "
        f"made_date={made_disp}; confirmed_date={conf_disp}; elapsed_calendar_days=not computable due to missing date"
    )
    write_prompt = (
        f"QUESTION: {question}\n"
        f"FACTS (verified by Python): {facts}\n"
        "Output ONLY a concise 1-2 sentence answer stating the recorded values and noting any missing/null date without inventing dates."
    )
    return llm_call(write_prompt, max_new_tokens=90)

print("Ready! Type 'train' for Training 5 (TPO453), enter any TPO question, or type 'quit' to stop.\n")
while True:
    try:
        q = input("Ask a question: ").strip()
    except (KeyboardInterrupt, EOFError):
        break
    if not q or q.lower() in ("quit", "exit", "q"):
        break
    if q.lower() == "train":
        q = train.loc[train["ID"] == DEFAULT_QID, "Question"].iloc[0]
    print(f"\n{get_official_answer(q)}\n")