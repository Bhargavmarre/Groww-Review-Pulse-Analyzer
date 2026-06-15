# 📊 Mutual Fund FAQ Assistant

> **Facts-only. No investment advice.**
> A RAG-powered chatbot that answers questions about SBI Mutual Fund schemes using official documents from SBI MF, AMFI, and SEBI.

---

## 📌 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Setup Instructions](#setup-instructions)
- [Data Sources](#data-sources)
- [Supported FAQ Topics](#supported-faq-topics)
- [Safety & Compliance](#safety--compliance)
- [Limitations](#limitations)
- [Disclaimer](#disclaimer)

---

## Overview

The **Mutual Fund FAQ Assistant** is a Retrieval-Augmented Generation (RAG) application that answers factual questions about SBI Mutual Fund schemes. It retrieves relevant information exclusively from official documents and generates grounded, concise answers using Groq.

### Key Features

| Feature | Detail |
|---|---|
| **Selected Product** | Groww |
| **AMC** | SBI Mutual Fund |
| **RAG Pipeline** | FAISS vector search + Groq LLM |
| **Embeddings** | `all-MiniLM-L6-v2` (Sentence Transformers) |
| **Vector DB** | FAISS (CPU) |
| **LLM** | `llama-3.3-70b-versatile` (Groq) |
| **Frontend** | Streamlit |
| **Sources** | SBI MF · AMFI · SEBI (official only) |
| **Schemes** | 5 SBI MF equity schemes |

### Covered Schemes

1. SBI Bluechip Fund (Large Cap)
2. SBI Flexicap Fund (Flexi Cap)
3. SBI Long Term Equity Fund — ELSS (Tax-saving)
4. SBI Small Cap Fund (Small Cap)
5. SBI Magnum Midcap Fund (Mid Cap)

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    User Interface                        │
│                  (Streamlit — app.py)                    │
└───────────────────────┬─────────────────────────────────┘
                        │ User Query
                        ▼
┌─────────────────────────────────────────────────────────┐
│                  Safety Guards                           │
│   ┌──────────────────┐   ┌────────────────────────┐     │
│   │   PII Detection  │   │  Refusal Topic Filter  │     │
│   │ (PAN/Aadhaar/OTP)│   │ (investment advice etc)│     │
│   └──────────────────┘   └────────────────────────┘     │
└───────────────────────┬─────────────────────────────────┘
                        │ Safe Query
                        ▼
┌─────────────────────────────────────────────────────────┐
│                  RAG Pipeline (rag_engine.py)            │
│                                                         │
│  1. Embed Query                                         │
│     └── SentenceTransformer (all-MiniLM-L6-v2)         │
│                                                         │
│  2. Retrieve Top-K Chunks                               │
│     └── FAISS IndexFlatIP (cosine similarity)          │
│                                                         │
│  3. Build Context Prompt                                │
│     └── Top-5 chunks + source metadata                  │
│                                                         │
│  4. Generate Answer                                     │
│     └── Groq `llama-3.3-70b-versatile` with strict system prompt │
│                                                         │
│  5. Return Answer + Source Citations                    │
└─────────────────────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────┐
│              Knowledge Base (FAISS Index)                │
│                                                         │
│  ┌─────────────────────────────────────────────────────┐ │
│  │  Official documents from `sources.csv`             │ │
│  │  (PDFs / Webpages / scheme documents)              │ │
│  └─────────────────────────────────────────────────────┘ │
│                                                         │
│  Sources: SBI MF · AMFI · SEBI                         │
└─────────────────────────────────────────────────────────┘
```

### RAG Pipeline Steps

1. **Load** — Download and ingest official documents listed in `sources.csv`
2. **Chunk** — `RecursiveCharacterTextSplitter` (size: 800, overlap: 150)
3. **Embed** — `all-MiniLM-L6-v2` produces 384-dim vectors
4. **Index** — `faiss.IndexFlatIP` stores all chunk embeddings
5. **Retrieve** — Top-5 most relevant document chunks for each query
6. **Generate** — Groq `llama-3.3-70b-versatile` with strict system prompt
7. **Respond** — Answer + official source URL + last updated date

---

## Project Structure

```
RAG-based Mutual Fund FAQ Chatbot/
│
├── app.py              # Streamlit front-end (UI + chat logic)
├── rag_engine.py       # RAG pipeline (embed · index · retrieve · generate)
├── sources.csv         # Official source URLs catalogue
├── requirements.txt    # Python dependencies
├── .env.example        # API key template (copy to .env)
├── disclaimer.txt      # Full legal disclaimer
├── sample_qa.md        # 10 example questions with answers
├── README.md           # This file
│
└── data/               # Auto-created at runtime
    ├── faiss_index.bin  # Persisted FAISS vector index
    └── chunks.pkl       # Serialised chunk metadata
```

---

## Setup Instructions

### Prerequisites

- Python 3.9 or higher
- A Groq API key from https://console.groq.com

---

### 1. Clone / Download the Project

```bash
# If using git
git clone <your-repo-url>
cd "RAG-based Mutual Fund FAQ Chatbot"

# Or simply navigate to the project folder
```

---

### 2. Create a Virtual Environment

```bash
# Create venv
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (macOS / Linux)
source venv/bin/activate
```

---

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note:** The first run downloads the `all-MiniLM-L6-v2` model (~90 MB). This is cached locally for subsequent runs.

---

### 4. Configure the API Key

**Option A — `.env` file (recommended for local use):**

```bash
# Copy the template
copy .env.example .env      # Windows
cp .env.example .env        # macOS/Linux

# Edit .env and add your key
GROQ_API_KEY=your_groq_api_key_here
# Optionally set a model
GROQ_MODEL=llama-3.3-70b-versatile
```

**Option B — Streamlit Sidebar:**
Enter your Groq API key directly in the sidebar.

**Option C — Streamlit Cloud Secrets (for deployment):**
Add `GROQ_API_KEY = "your_groq_api_key_here"` in your Streamlit Cloud app's Secrets settings.

---

### 5. Run the Application

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

---

## Submission Deliverables

The project submission includes:

- ✔ Working Prototype
- ✔ Sources CSV
- ✔ README
- ✔ Sample Q&A
- ✔ Disclaimer

**Selected Product:** Groww

**AMC:** SBI Mutual Fund

**Schemes:**

- SBI Bluechip Fund
- SBI Flexicap Fund
- SBI Long Term Equity Fund (ELSS)
- SBI Small Cap Fund
- SBI Magnum Midcap Fund

---

### 6. First-Run Behaviour

On the first run, the app will:
1. Build the FAISS index from official documents listed in `sources.csv`
2. Save `data/faiss_index.bin` and `data/chunks.pkl` for future runs
3. Ready to answer questions immediately

Subsequent runs load the pre-built index from disk (fast startup).

---

## Deploying to Streamlit Cloud

1. Push your project to a **GitHub repository**
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → select your repo → set `app.py` as the main file
4. Under **Advanced settings → Secrets**, add:
   ```toml
   GROQ_API_KEY = "your_groq_api_key_here"
   ```
5. Click **Deploy**

> The `data/` folder (FAISS index) will be rebuilt on each cold start in Streamlit Cloud.
>
> **Selected Product:** Groww
>
> The answer pipeline is built from official documents and document chunks, not hardcoded facts.

---

## Data Sources

All information is sourced exclusively from official documents:

| Source | Type | URL |
|--------|------|-----|
| SBI Bluechip Fund | Factsheet / KIM / SID | https://www.sbimf.com/en-us/schemes/equity-schemes/sbi-blue-chip-fund |
| SBI Flexicap Fund | Factsheet / KIM / SID | https://www.sbimf.com/en-us/schemes/equity-schemes/sbi-flexicap-fund |
| SBI Long Term Equity Fund | Factsheet / KIM / SID | https://www.sbimf.com/en-us/schemes/equity-schemes/sbi-long-term-equity-fund |
| SBI Small Cap Fund | Factsheet / KIM / SID | https://www.sbimf.com/en-us/schemes/equity-schemes/sbi-small-cap-fund |
| SBI Magnum Midcap Fund | Factsheet / KIM / SID | https://www.sbimf.com/en-us/schemes/equity-schemes/sbi-magnum-midcap-fund |
| AMFI India | FAQ / Glossary / Tax | https://www.amfiindia.com/investor-corner/knowledge-center |
| SEBI | Regulations / Circulars | https://www.sebi.gov.in/legal/regulations |

Full source catalogue: [`sources.csv`](sources.csv)

---

## Supported FAQ Topics

| Topic | Example Question |
|-------|-----------------|
| Expense Ratio | What is the TER of SBI Bluechip Fund? |
| Exit Load | What is the exit load for SBI Small Cap Fund? |
| Minimum SIP | What is the minimum SIP for SBI Flexicap Fund? |
| Minimum Lump Sum | What is the minimum one-time investment in SBI Bluechip Fund? |
| Lock-in Period | What is the lock-in period for SBI LTEF ELSS? |
| ELSS / Tax Benefit | Does SBI Long Term Equity Fund offer Section 80C benefits? |
| Riskometer | What is the risk rating of SBI Magnum Midcap Fund? |
| Benchmark Index | What is the benchmark for SBI Small Cap Fund? |
| Fund Category | What category does SBI Flexicap Fund belong to? |
| Account Statement | How do I download my SBI MF account statement? |
| Capital Gains | How do I get my capital gains statement from SBI MF? |
| KYC | What documents are needed for mutual fund KYC? |
| NAV | What is NAV and how is it calculated? |
| SIP General | How does a SIP work in a mutual fund? |
| Tax on MF | What is the tax on equity mutual fund gains? |

---

## Safety & Compliance

### Refusal Logic

The assistant **automatically refuses** questions containing:

| Trigger Phrase | Example |
|----------------|---------|
| `should I invest` | "Should I invest in SBI Bluechip Fund?" |
| `should I buy / sell` | "Should I buy SBI Small Cap Fund now?" |
| `best mutual fund` | "What is the best mutual fund?" |
| `recommend a fund` | "Recommend a good ELSS fund" |
| `highest returns` | "Which fund gives highest returns?" |
| `future returns` | "What returns will SBI Flexicap give?" |
| `portfolio allocation` | "How should I allocate my portfolio?" |
| `investment strategy` | "What is the best investment strategy?" |

**Refusal response:**
> "I can only provide factual information from official mutual fund documents and cannot provide investment advice or recommendations."

### PII Guard

The assistant detects and blocks queries containing:
- PAN card numbers
- Aadhaar numbers
- Mobile numbers (10-digit)
- Email addresses
- OTP mentions
- Passwords / PINs

**PII response:**
> "Please do not share personal or sensitive financial information."

### No-Knowledge Fallback

If retrieved context does not contain the answer:
> "I could not find that information in the approved sources."

---

## Limitations

1. **Document Ingestion** — Answers are based on downloaded official documents listed in `sources.csv`. Scheme details may change and should always be verified in the latest source documents.
2. **No Real-time Data** — NAV, AUM, and portfolio holdings are not fetched live.
3. **PDF Ingestion** — Automated PDF scraping may be blocked by some AMC websites; manual uploads are not yet supported.
4. **5 Schemes Only** — Coverage is limited to the 5 SBI MF schemes listed above.
5. **Language** — English only.
6. **Internet Access** — Required for Groq API calls. The FAISS index runs locally.

---

## Disclaimer

> This assistant provides factual information retrieved from official mutual fund documents. It does **not** provide investment advice, recommendations, or return predictions.
>
> Mutual fund investments are subject to market risks. Please read all scheme-related documents carefully before investing. Past performance does not guarantee future results.
>
> For complete disclaimer, see [`disclaimer.txt`](disclaimer.txt).

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Frontend | Streamlit ≥ 1.28 |
| LLM | Groq `llama-3.3-70b-versatile` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector DB | FAISS (CPU) |
| Document Processing | LangChain + pypdf |
| Web Scraping | BeautifulSoup4 + Requests |
| Environment | python-dotenv |

---

*Built with ❤️ for factual, responsible mutual fund information. Not affiliated with SBI Mutual Fund, AMFI, or SEBI.*

---

## Groww Review Pulse Analyzer

This workspace now includes a separate Streamlit tool to analyse Groww App Store / Play Store reviews and generate a concise weekly product pulse.

Files:

- `groww_pulse_app.py` — Streamlit app to upload CSV, extract themes, generate `weekly_note.md`, `email_draft.md`, and a PDF.

### Setup

1. Ensure the project's virtual environment is active (see earlier instructions).
2. Install updated dependencies:

```bash
pip install -r requirements.txt
```

3. Run the Pulse Analyzer:

```bash
streamlit run groww_pulse_app.py
```

### Theme Legend

- Themes are derived via TF-IDF + KMeans clustering over review text.
- Up to 5 themes are produced; the app ranks them by prevalence and presents the top 3.
- Representative quotes are de-identified using simple regex-based PII removal.

### Groq Integration (optional)

- The app can optionally use Groq to extract human-friendly themes and actions. Set the `GROQ_API_KEY` in your `.env` or Streamlit secrets.
- If your Groq instance uses a custom endpoint, set `GROQ_API_URL` in `.env` (for example: `https://api.groq.com/v1/generate` or `https://api.groq.ai/v1/completions`). The app will try several common endpoints by default.
- If Groq fails or is not configured, the app falls back to the local TF-IDF + KMeans extractor (recommended for offline runs).

### New: Embeddings-based extractor

- The app now supports an embeddings-based extractor using `sentence-transformers` (`all-MiniLM-L6-v2` by default). This typically produces higher-quality clusters and semantic labels.
- If `sentence-transformers` is not installed or fails, the app will fall back to the TF-IDF + KMeans extractor.

### Rerun Process

1. Upload a fresh CSV (columns: `rating`, `title`, `text`, `date`).
2. Adjust the `Weeks to include` slider (8–12) and `Maximum themes` (1–5).
3. Click `Generate files` to download `weekly_note.md`, `email_draft.md`, and a PDF.

### Constraints & Safety

- The tool strips obvious PII (emails, @usernames, long numeric IDs, 10-digit numbers) before displaying or exporting.
- Final content is constrained to a maximum of 250 words where noted.

---

