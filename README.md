# GenAI for Good Challenge — Municipal QA System (Phase 1, Track 1)

A hybrid **Python + Compact LLM (`Qwen2.5-3B-Instruct` / `Qwen3-1.7B`)** question-answering pipeline built for the **GenAI for Good Challenge (Zindi Track 1: Technical Assessment)**.

The objective of this project is to automatically answer **600 real-world municipal data questions** across three urban domains—**Transport**, **Buildings & Energy**, and **Urban Greenery**—by extracting exact values from **188 frozen source documents** and generating concise, verifiable answers paired with strict source citations.

---

## Table of Contents

1. [Project Overview & Architecture](#1-project-overview--architecture)
2. [Complete Directory & File Reference](#2-complete-directory--file-reference)
3. [Competition Rules, Constraints & Evaluation Metric](#3-competition-rules-constraints--evaluation-metric)
4. [How the Hybrid Pipeline Works (Step-by-Step)](#4-how-the-hybrid-pipeline-works-step-by-step)
5. [Environment Setup (Local VS Code & Kaggle GPU)](#5-environment-setup-local-vs-code--kaggle-gpu)
6. [Submission Format Requirements](#6-submission-format-requirements)

---

## 1. Project Overview & Architecture

Municipal datasets come in messy, real-world formats—Excel workbooks (`.xlsx`), OpenDocument spreadsheets (`.ods`), GeoJSON boundaries (`.geojson`), GeoPackages (`.gpkg`), CSV tables (`.csv`), PDFs (`.pdf`), and GTFS transit feeds. Small language models (under 3 billion parameters) are great at reading questions and writing fluent sentences, **but they are unreliable at doing exact arithmetic, reading spreadsheet coordinates, or computing geospatial polygon areas on their own.**

To solve this without hallucinations, this project separates **reasoning/phrasing** from **data lookup/math**:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                         HYBRID QA PIPELINE                              │
│                                                                         │
│  [1. Question + Context + Source_IDs]                                   │
│                 │                                                       │
│                 ▼                                                       │
│  [2. UNDERSTAND (Python Rules / LLM Planner)]                           │
│      Identifies target file(s), sheet/layer, keys, and math operation.  │
│                 │                                                       │
│                 ▼                                                       │
│  [3. EXTRACT & COMPUTE (Deterministic Python)]                          │
│      Reads exact cells/geometries, runs arithmetic (EPSG:27700, dates,  │
│      percentages, GTFS transfers), and logs exact cell/row locators.    │
│                 │                                                       │
│                 ▼                                                       │
│  [4. SYNTHESIZE ANSWER (Compact LLM <= 3B params)]                      │
│      Writes a 1–3 sentence answer using ONLY Python-verified facts.     │
│                 │                                                       │
│                 ▼                                                       │
│  [5. VERIFY & FORMAT (Python Guardrails)]                               │
│      Asserts exact numbers/units exist in output & appends Evidence.    │
└─────────────────────────────────────────────────────────────────────────┘
```

* **Python handles all facts:** File discovery, spreadsheet cell parsing, geospatial area projection (`EPSG:27700`), date math, percentage shares, and evidence citation strings.
* **The LLM handles language:** Parsing natural-language queries and turning verified Python dictionaries into clean, human-readable answer sentences.

---

## 2. Complete Directory & File Reference

Below is a complete description of every folder, dataset file, notebook, and script in this workspace:

### A. Project Workspace Structure

```text
modelTraining/
├── Archive/                        # Official competition data folder
│   ├── sources/                    # Extracted 188 frozen municipal source files (SRC_*)
│   ├── AllowedDatasets.csv         # Official rules on which datasets can be used for training
│   ├── SampleSubmission.md         # Blank submission template with all 600 Test IDs
│   ├── SourceManifest.csv          # Master catalog mapping Source_IDs to original filenames
│   ├── SourceMaterials.zip         # Compressed archive of the 188 source files
│   ├── Test.csv                    # 600 hidden evaluation questions (no answers included)
│   └── Train.csv                   # 9 labeled development questions with reference answers
├── codes/                          # Custom Python scripts
│   └── codes.py                    # Main inference & question-answering script
├── venv/                           # Python virtual environment (torch, transformers, pandas, etc.)
├── StarterNotebook.ipynb           # Organizers' official baseline walkthrough notebook
└── Zindi_Demo_Files_to_Training.ipynb # Step-by-step beginner guide & LoRA fine-tuning demo
```

### B. Detailed Description of Every Document

| File Name | Format | Role / Analogy | Detailed Description |
| :--- | :--- | :--- | :--- |
| **`Train.csv`** | CSV Table | **Practice Exam + Answer Key** | Contains **9 worked examples** (3 per domain: `urban_greenery`, `transport`, `buildings_energy`). Includes 8 columns: `ID`, `Case_ID`, `Domain`, `Question`, `Context`, `Source_IDs`, `Answer`, and `Evidence`. Used to verify pipeline logic and scoring locally. |
| **`Test.csv`** | CSV Table | **Final Exam Paper** | Contains **600 evaluation questions** across 155 `Case_ID` groups (`buildings_energy`: 261, `urban_greenery`: 191, `transport`: 148). Has the same input columns (`ID`, `Case_ID`, `Domain`, `Question`, `Context`, `Source_IDs`) **without** `Answer` or `Evidence`. |
| **`SampleSubmission.md`** | Markdown | **Blank Answer Sheet** | The exact submission template containing all **600 Test question IDs** in required order. Every placeholder (`Write your answer here.` and `- SOURCE_ID \| locator \| supported claim`) must be replaced with real predictions. |
| **`SourceManifest.csv`** | CSV Table | **Library Catalog** | Maps all **188 frozen source files** (`22` Train files + `166` Test files). Columns include `Source_ID` (e.g., `SRC_4b81bb5b1c48`), `File` (path inside `sources/`), `Original_File` (e.g., `zones-2026-06-23.geojson`), `Source_Set` (`Train` or `Test`), `Publisher`, `Licence`, and `Bytes`. |
| **`SourceMaterials.zip`** | ZIP Archive | **Frozen Data Library** | Contains the exact 188 frozen source documents inside a `sources/` directory. Ensures every participant uses the exact same snapshot rather than live web data. |
| **`AllowedDatasets.csv`** | CSV Table | **Competition Rulebook** | Lists all **34 source datasets** (`3` marked `Train`, `31` marked `Test`). Explicitly defines `Permitted_use`: only the 3 `Train` datasets may be used for model training/fine-tuning; the 31 `Test` datasets are strictly **inference-only**. |
| **`StarterNotebook.ipynb`** | Jupyter Notebook | **Organizers' Baseline** | Official baseline notebook demonstrating data extraction, interactive mapping (`folium`), Ollama/Qwen3-1.7B inference, the element-level evaluation rubric, and submission validation checks. |
| **`Zindi_Demo_Files_to_Training.ipynb`** | Jupyter Notebook | **Beginner Tutorial & LoRA Guide** | A 7-part walkthrough explaining the competition tracks, files, the 6-step hybrid pipeline, synthetic training data generation from `trees.csv`, and LoRA fine-tuning on Google Colab. |
| **`codes/codes.py`** | Python Script | **Production QA Pipeline** | Custom Python script implementing deterministic extraction (GeoJSON area calculation in `EPSG:27700`, `.ods`/`.xlsx` cell parsing, CSV date arithmetic) paired with Hugging Face `Qwen` inference and verification assertions. |

---

## 3. Competition Rules, Constraints & Evaluation Metric

### Strict Model & Budget Limits
* **Model Size Cap:** Maximum **1 generative checkpoint** with **$\le 3\text{B}$ (3 billion) total parameters** (e.g., `Qwen/Qwen2.5-3B-Instruct` or `Qwen/Qwen3-1.7B`).
* **Per-Question Compute Budget:** Maximum **15 model calls** and **12,000 generated tokens** (including any thinking tokens) per question.
* **Data Usage Rule:** You may **only** train or fine-tune on the **3 datasets** marked `Train` in `AllowedDatasets.csv`:
  1. `dft bus 2026` (UK Department for Transport)
  2. `hsy energy 2024` (HSY / Helsinki Region Infoshare)
  3. `liverpool tpo 2026` (Liverpool City Council)
  *(Using any `Test` file for training or fine-tuning is strictly prohibited.)*

### Scoring Formula
Each required answer element is evaluated independently by an LLM judge against verified references for **correctness** ($c \in \{0, 0.5, 1\}$) and **evidence support** ($e \in \{0, 0.5, 1\}$):

$$\text{Element Score} = 0.8 \times c + 0.2 \times (c \times e)$$

* **Crucial Takeaway:** Evidence cannot earn points if the answer itself is wrong ($c = 0 \implies \text{Score} = 0$). Matching numbers with the wrong unit, wrong rounding, or wrong scope receive $c = 0$.
* **Topic Weighting:** Question scores are averaged within cases and then across the three domains (`Transport`, `Buildings & Energy`, `Urban Greenery`) with **equal $\frac{1}{3}$ weight** per domain.

---

## 4. How the Hybrid Pipeline Works (Step-by-Step)

1. **Read `Question` and `Context`:** The `Context` column defines mandatory domain rules (e.g., *"British National Grid metres, rounded to 2 decimal places"*, *"do not repair geometries"*, or *"treat `[z]` as not applicable, not zero"*). Ignoring `Context` causes wrong answers.
2. **Resolve `Source_IDs` via `SourceManifest.csv`:** Look up the exact `SRC_<hash>__<Original_File>` path in `Archive/sources/`.
3. **Deterministic Python Computation:**
   * **GeoJSON / GeoPackage (`urban_greenery`):** Project coordinates to `EPSG:27700` (British National Grid) without altering geometry, compute exact polygon area in $\text{m}^2$, and divide by $10{,}000$ for hectares.
   * **Spreadsheets (`.ods` / `.xlsx` for `transport` & `buildings_energy`):** Read exact cell coordinates (e.g., `BUS04aii` cells `C26:D26`), inspect the `Notes` tab for footnote markers like `[z]`, and compute percentage shares or differences in Python.
   * **CSV Registers (`trees-dataset-2026-06-23.csv`):** Filter by exact reference ID (e.g., `TPO453`) and compute ISO calendar date differences.
4. **LLM Answer Synthesis:** Pass only the `Question`, `Context`, and Python's verified `FACTS` dictionary to `Qwen2.5-3B-Instruct` (`do_sample=False`, `temperature=0`) to produce a 1–2 sentence response.
5. **Post-Generation Safety Assertion:** Python verifies that all computed numbers and units appear verbatim in the generated text before writing the Markdown block.

---

## 5. Environment Setup (Local VS Code & Kaggle GPU)

### Option A: Local Setup (Windows / VS Code)
1. Open the `modelTraining` folder in VS Code.
2. Activate the virtual environment in Git Bash:
   ```bash
   source venv/Scripts/activate
   ```
3. Select the interpreter in VS Code (`Ctrl + Shift + P` $\rightarrow$ **Python: Select Interpreter** $\rightarrow$ `.\venv\Scripts\python.exe`).
4. Install required dependencies:
   ```bash
   pip install pandas torch transformers accelerate geopandas openpyxl odfpy pypdf
   ```
5. Run the pipeline:
   ```bash
   python codes/codes.py
   ```

### Option B: Kaggle Notebook Setup (Recommended for Fast GPU Inference)
1. Upload the `Archive` folder (containing `Train.csv`, `Test.csv`, `SourceManifest.csv`, and `SourceMaterials.zip` or `sources/`) as a Kaggle Dataset via **+ Add Input**.
2. In Kaggle **Notebook Options** (right sidebar):
   * Set **Accelerator** to **GPU T4 x2** or **GPU P100**.
   * Set **Internet** to **On** (required to download `Qwen/Qwen2.5-3B-Instruct` weights from Hugging Face on the first run).
3. Use dynamic `Path("/kaggle/input").rglob(...)` discovery so the script locates files regardless of dataset mount subpaths, and write the final `Submission.md` to `/kaggle/working/Submission.md`.

---

## 6. Submission Format Requirements

The final output file (`Submission.md`) must strictly mirror `SampleSubmission.md`:

```markdown
# Submission

## 0044bdd2-0acc-4876-a094-6257c2879406

Your concise, factual answer sentence with exact units and rounding.

### Evidence
- SRC_xxxxxxxxxxxx | original_filename.ext, exact_locator | supported claim
```

### Pre-Submission Checklist
* All **600 Test IDs** appear **exactly once** and in the **exact same order** as `Test.csv` / `SampleSubmission.md`.
* No placeholder text (`Write your answer here.`) remains anywhere in the file.
* Every answer section is non-empty and contains no stray `## ` markdown headers.
* Every evidence line follows the single-line `SOURCE_ID | locator | supported claim` format with no line breaks inside a bullet.