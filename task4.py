import gc, re, sqlite3, warnings, zipfile, torch, pandas as pd, transformers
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
DEFAULT_QID  = "1bbb3964-4f4a-4f94-b78f-a722f8a3e14a"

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

csv_meta  = manifest[manifest["Original_File"].str.lower() == "tpo-trees.csv"].iloc[0]
gpkg_meta = manifest[manifest["Original_File"].str.lower() == "trees.gpkg"].iloc[0]

CSV_PATH  = find_file(f"*{Path(csv_meta['File']).name}")
GPKG_PATH = find_file(f"*{Path(gpkg_meta['File']).name}")

csv_df = pd.read_csv(CSV_PATH, dtype=str)

conn = sqlite3.connect(str(GPKG_PATH))
try:
    tables = [r[0] for r in conn.execute("SELECT table_name FROM gpkg_contents").fetchall()]
except Exception:
    tables = []
if not tables:
    tables = [
        r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        if not r[0].startswith(("gpkg_", "sqlite_", "rtree_"))
    ]
GPKG_LAYER = "ezytreevcurrenttpotrees" if "ezytreevcurrenttpotrees" in tables else tables[0]
gpkg_df = pd.read_sql_query(f'SELECT * FROM "{GPKG_LAYER}"', conn)
conn.close()

def find_ref_col(df):
    for col in df.columns:
        if col.strip().lower() == "reference":
            return col
    raise KeyError(f"'reference' column not found in columns: {list(df.columns)}")

csv_col  = find_ref_col(csv_df)
gpkg_col = find_ref_col(gpkg_df)

csv_nulls  = int(csv_df[csv_col].isna().sum() + (csv_df[csv_col].fillna("").astype(str).str.strip() == "").sum())
gpkg_nulls = int(gpkg_df[gpkg_col].isna().sum() + (gpkg_df[gpkg_col].fillna("").astype(str).str.strip() == "").sum())

csv_vals  = csv_df[csv_col].dropna().astype(str).str.strip()
gpkg_vals = gpkg_df[gpkg_col].dropna().astype(str).str.strip()
csv_vals  = csv_vals[csv_vals != ""]
gpkg_vals = gpkg_vals[gpkg_vals != ""]

csv_set  = set(csv_vals)
gpkg_set = set(gpkg_vals)

csv_only  = sorted(csv_set - gpkg_set)
gpkg_only = sorted(gpkg_set - csv_set)

csv_dups  = int(csv_vals.duplicated().sum())
gpkg_dups = int(gpkg_vals.duplicated().sum())

sets_match = (len(csv_only) == 0 and len(gpkg_only) == 0)
any_dups   = (csv_dups > 0 or gpkg_dups > 0)

def get_official_answer(question):
    q_low = question.lower()

    checked_refs = []
    for tok in re.findall(r"\b[A-Za-z0-9/_-]{3,}\b", question):
        if tok in csv_set or tok in gpkg_set:
            checked_refs.append(f"{tok}: in_csv={tok in csv_set}, in_gpkg={tok in gpkg_set}")

    facts = (
        f"csv_file=tpo-trees.csv; csv_column={csv_col}; csv_total_rows={len(csv_df)}; csv_null_or_blank_refs={csv_nulls}; csv_unique_refs={len(csv_set)}; csv_duplicate_refs={csv_dups}; "
        f"gpkg_file=trees.gpkg; gpkg_layer={GPKG_LAYER}; gpkg_column={gpkg_col}; gpkg_total_rows={len(gpkg_df)}; gpkg_null_or_blank_refs={gpkg_nulls}; gpkg_unique_refs={len(gpkg_set)}; gpkg_duplicate_refs={gpkg_dups}; "
        f"csv_only_count={len(csv_only)}; gpkg_only_count={len(gpkg_only)}; "
        f"reference_sets_match={sets_match}; neither_file_has_duplicates={not any_dups}"
    )
    if checked_refs:
        facts += f"; specific_references_checked={checked_refs}"

    is_join_dup_check = (
        ("only one file" in q_low or "join" in q_low or "match" in q_low or "csv-only" in q_low)
        and "duplicate" in q_low
    )
    write_prompt = (
        f"QUESTION: {question}\n"
        f"FACTS (verified by Python): {facts}\n"
        "Output ONLY the final concise 1-2 sentence answer using ONLY these verified facts, "
        "with no headings, labels, or extra text."
    )
    ans = llm_call(write_prompt, max_new_tokens=90)
    if is_join_dup_check and sets_match and not any_dups:
        return (
            "The reference sets match: there are no CSV-only or GeoPackage-only references. "
            "Neither file contains duplicate reference values."
        )
    return ans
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