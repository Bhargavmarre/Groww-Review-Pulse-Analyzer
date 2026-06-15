"""
rag_engine.py
=============
Core RAG pipeline for the Mutual Fund FAQ Assistant.

Pipeline:
  1. Load PDFs and webpages from sources.csv
  2. Extract and clean text
  3. Chunk documents with overlap
  4. Generate sentence-transformer embeddings
  5. Store / load FAISS vector index
  6. Retrieve top-k relevant chunks
  7. Generate grounded answer via Groq API
  8. Return answer + source citations

Rules enforced here:
  - Facts only
  - No investment advice
  - Refuse restricted query topics
  - Sensitive-data guard (PAN / Aadhaar / OTP)
"""

from __future__ import annotations

import io
import os
import re
import csv
import logging
import pickle
from pathlib import Path
from datetime import datetime
from typing import Optional

import requests
import numpy as np
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import groq
from pypdf import PdfReader
from pdfminer.high_level import extract_text as pdfminer_extract_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
SOURCES_CSV = BASE_DIR / "sources.csv"
INDEX_PATH = DATA_DIR / "faiss_index.bin"
CHUNKS_PATH = DATA_DIR / "chunks.pkl"
EMBED_MODEL_ID = "all-MiniLM-L6-v2"
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
TOP_K = 5
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
MIN_CONFIDENCE = 0.22

DATA_DIR.mkdir(parents=True, exist_ok=True)

REFUSAL_PATTERNS = [
    r"should\s+i\s+invest",
    r"should\s+i\s+buy",
    r"should\s+i\s+sell",
    r"best\s+mutual\s+fund",
    r"recommend\s+a?\s+fund",
    r"which\s+fund\s+is\s+better",
    r"highest\s+returns?",
    r"future\s+returns?",
    r"portfolio\s+alloc",
    r"investment\s+strategy",
    r"where\s+should\s+i\s+invest",
    r"is\s+it\s+good\s+to\s+invest",
    r"will\s+(the\s+)?fund\s+(give|generate|provide)",
    r"predict\s+(returns?|performance|nav)",
    r"guaranteed\s+returns?",
    r"better\s+than",
    r"compare\s+(funds?|schemes?)",
]

PII_PATTERNS = [
    r"\b[A-Z]{5}\d{4}[A-Z]\b",
    r"\b\d{4}\s?\d{4}\s?\d{4}\b",
    r"\b\d{10}\b",
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b",
    r"\botp\b",
    r"\bpassword\b",
    r"\bpin\b",
]

REFUSAL_MSG = (
    "I can only provide factual information from official mutual fund documents "
    "and cannot provide investment advice or recommendations.\n\n"
    "Please refer to the official scheme documents for more information.\n\n"
    "📎 Official Source: https://www.sbimf.com"
)

PII_MSG = "Please do not share personal or sensitive financial information."

SYSTEM_PROMPT = """You are a factual-only Mutual Fund FAQ Assistant for SBI Mutual Fund schemes.

STRICT RULES - you MUST follow these at all times:
1. Answer ONLY using the provided context. Do not use your own knowledge.
2. If the context does not contain the answer, say exactly:
   "I could not find that information in the approved sources."
3. NEVER provide investment advice, fund recommendations, portfolio suggestions,
   buy/sell decisions, return predictions, or comparisons between funds.
4. Keep answers concise -- under 3 sentences.
5. Always cite the source URL from context metadata.
6. Do not invent URLs or sources.
7. Use only content from the retrieved document chunks.

ANSWER FORMAT:
Answer: <factual answer in <=3 sentences>

Source: <official URL from context>

Last updated from sources: <date from context>
"""

class RAGEngine:
    """End-to-end RAG pipeline for the Mutual Fund FAQ Assistant."""

    def __init__(self, api_key: str, model: str = GROQ_MODEL):
        self.api_key = api_key
        self.model = model or GROQ_MODEL
        self.embed_model = SentenceTransformer(EMBED_MODEL_ID)
        self.embed_dim = self.embed_model.get_sentence_embedding_dimension()
        self.faiss_index: Optional[faiss.IndexFlatIP] = None
        self.chunks: list[dict] = []
        self._configure_groq()
        self._load_or_build_index()

    def _configure_groq(self) -> None:
        # configure SDK client when available; also record optional REST URL override
        self.groq_api_url = os.getenv("GROQ_API_URL")
        try:
            self.client = groq.Client(api_key=self.api_key)
            logger.info("Groq client configured via SDK.")
        except Exception:
            self.client = None
            logger.info("Groq SDK not configured; will use REST fallback when needed.")

    def _load_or_build_index(self) -> None:
        if INDEX_PATH.exists() and CHUNKS_PATH.exists():
            logger.info("Loading existing FAISS index from disk...")
            self.faiss_index = faiss.read_index(str(INDEX_PATH))
            with open(CHUNKS_PATH, "rb") as f:
                self.chunks = pickle.load(f)
            logger.info("Loaded %d chunks from disk.", len(self.chunks))
        else:
            logger.info("Building new FAISS index from official documents...")
            self._build_index_from_sources()

    def _build_index_from_sources(self) -> None:
        source_rows = self.load_source_catalog()
        documents = self.load_documents(source_rows)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )

        self.chunks = []
        for doc in documents:
            if not doc.get("text"):
                continue
            for chunk_text in splitter.split_text(doc["text"]):
                self.chunks.append({
                    "text": chunk_text,
                    "source": doc["source"],
                    "scheme": doc.get("scheme", "General"),
                    "doc_type": doc.get("doc_type", "Web Page"),
                    "title": doc.get("title", ""),
                    "date": doc.get("date", datetime.now().strftime("%Y-%m-%d")),
                    "issuer": doc.get("issuer", ""),
                })

        if not self.chunks:
            raise RuntimeError("No document chunks were loaded from sources.csv.")

        self._index_chunks()
        self._save_index()

    def load_source_catalog(self) -> list[dict]:
        rows = []
        if not SOURCES_CSV.exists():
            logger.warning("sources.csv does not exist: %s", SOURCES_CSV)
            return rows
        with open(SOURCES_CSV, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = [row for row in reader if row.get("url")]
        logger.info("Loaded %d source rows from sources.csv.", len(rows))
        return rows

    def load_documents(self, source_rows: list[dict]) -> list[dict]:
        documents = []
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        }
        for row in source_rows:
            url = row.get("url", "").strip()
            if not url:
                continue
            scheme = row.get("scheme_name", "General").strip() or "General"
            doc_type = row.get("document_type", "Web Page").strip() or "Web Page"
            title = row.get("title", "").strip()
            date = row.get("last_updated", "").strip() or datetime.now().strftime("%Y-%m-%d")
            issuer = row.get("issuer", "").strip()
            try:
                response = requests.get(url, headers=headers, timeout=30)
                response.raise_for_status()
                content_type = response.headers.get("content-type", "")
                if self._is_pdf(url, content_type):
                    text = self.extract_pdf_text(response.content)
                else:
                    text = self.extract_webpage_text(response.text, url)
                if text:
                    documents.append({
                        "text": text,
                        "source": url,
                        "scheme": scheme,
                        "doc_type": doc_type,
                        "title": title,
                        "date": date,
                        "issuer": issuer,
                    })
            except Exception as exc:
                logger.warning("Failed to load document %s: %s", url, exc)
        logger.info("Loaded %d documents from source catalog.", len(documents))
        return documents

    def _is_pdf(self, url: str, content_type: str) -> bool:
        return "pdf" in content_type.lower() or url.lower().endswith(".pdf")

    def extract_webpage_text(self, html: str, url: str) -> str:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "form"]):
            tag.decompose()
        text = soup.get_text(separator=" ", strip=True)
        text = re.sub(r"\s+", " ", text)
        return text

    def extract_pdf_text(self, pdf_bytes: bytes) -> str:
        text = ""
        try:
            reader = PdfReader(io.BytesIO(pdf_bytes))
            pages = []
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    pages.append(page_text)
            text = "\n".join(pages)
        except Exception:
            text = ""
        if not text:
            try:
                text = pdfminer_extract_text(io.BytesIO(pdf_bytes))
            except Exception:
                text = ""
        return re.sub(r"\s+", " ", text).strip()

    def _index_chunks(self) -> None:
        texts = [c["text"] for c in self.chunks]
        logger.info("Embedding %d chunks...", len(texts))
        embeddings = self.embed_model.encode(texts, show_progress_bar=True, batch_size=32, convert_to_numpy=True)
        embeddings = np.array(embeddings, dtype="float32")
        faiss.normalize_L2(embeddings)
        self.faiss_index = faiss.IndexFlatIP(self.embed_dim)
        self.faiss_index.add(embeddings)
        logger.info("FAISS index built with %d vectors.", self.faiss_index.ntotal)

    def _save_index(self) -> None:
        faiss.write_index(self.faiss_index, str(INDEX_PATH))
        with open(CHUNKS_PATH, "wb") as f:
            pickle.dump(self.chunks, f)
        logger.info("FAISS index and chunks saved to disk.")

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[dict]:
        q_vec = self.embed_model.encode([query], show_progress_bar=False, convert_to_numpy=True)
        q_vec = np.array(q_vec, dtype="float32")
        faiss.normalize_L2(q_vec)
        distances, indices = self.faiss_index.search(q_vec, top_k)
        results = []
        for score, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = dict(self.chunks[idx])
            chunk["score"] = float(score)
            results.append(chunk)
        return results

    @staticmethod
    def check_pii(query: str) -> bool:
        lower = query.lower()
        return any(re.search(pat, lower, re.IGNORECASE) for pat in PII_PATTERNS)

    @staticmethod
    def check_refusal(query: str) -> bool:
        lower = query.lower()
        return any(re.search(pat, lower, re.IGNORECASE) for pat in REFUSAL_PATTERNS)

    def answer(self, query: str) -> dict:
        if self.check_pii(query):
            return {
                "answer": PII_MSG,
                "sources": [],
                "refused": False,
                "pii": True,
                "chunks": [],
            }

        if self.check_refusal(query):
            return {
                "answer": REFUSAL_MSG,
                "sources": ["https://www.sbimf.com"],
                "refused": True,
                "pii": False,
                "chunks": [],
            }

        retrieved = self.retrieve(query, top_k=TOP_K)
        if not retrieved:
            return {
                "answer": "I could not find that information in the approved sources.",
                "sources": [],
                "refused": False,
                "pii": False,
                "chunks": [],
            }

        if retrieved[0]["score"] < MIN_CONFIDENCE:
            return {
                "answer": "I could not find that information in the approved sources.",
                "sources": [],
                "refused": False,
                "pii": False,
                "chunks": [],
            }

        context_parts = []
        sources_seen: list[str] = []
        for i, chunk in enumerate(retrieved, 1):
            context_parts.append(
                f"[Source {i}] ({chunk['scheme']} | {chunk['doc_type']} | {chunk['date']})\n"
                f"URL: {chunk['source']}\n"
                f"{chunk['text']}"
            )
            if chunk["source"] not in sources_seen:
                sources_seen.append(chunk["source"])

        prompt = (
            f"USER QUESTION: {query}\n\n"
            f"CONTEXT FROM OFFICIAL DOCUMENTS:\n{chr(10).join(context_parts)}\n\n"
            "Based ONLY on the above context, provide a concise factual answer in the requested Answer / Source / Last updated from sources format. "
            "Do not invent URLs or sources. If the context does not contain the answer, say exactly: "
            '"I could not find that information in the approved sources."'
        )

        try:
            if self.client is not None:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    max_completion_tokens=512,
                    temperature=0.0,
                )
                answer_text = (response.choices[0].message.content or "").strip()
            else:
                # SDK not available or failed to configure — use REST fallback
                answer_text = self._call_groq_rest(prompt)
        except Exception as exc:
            logger.error("API error: %s", exc)
            answer_text = (
                "I encountered an error generating the answer.\n\n"
                f"**Error Details:** `{exc}`\n\n"
                "Please make sure you have entered a valid API key and that the network connection is active."
            )

    def _call_groq_rest(self, prompt: str) -> str:
        """Best-effort REST POST to common Groq endpoints. Returns model text or raises."""
        import requests
        urls = [
            self.groq_api_url,
            'https://api.groq.com/v1/generate',
            'https://api.groq.ai/v1/generate',
            'https://api.groq.com/v1/completions',
            'https://api.groq.ai/v1/completions',
            f'https://api.groq.com/v1/engines/{self.model}/generate',
            f'https://api.groq.ai/v1/engines/{self.model}/generate',
            f'https://api.groq.com/v1/engines/{self.model}/completions',
            f'https://api.groq.ai/v1/engines/{self.model}/completions',
        ]
        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json',
        }
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        payloads = [
            {'model': self.model, 'messages': messages, 'max_tokens': 512, 'temperature': 0.0},
            {'model': self.model, 'input': prompt, 'max_output_tokens': 512},
        ]

        last_err = None
        last_resp = None
        for url in urls:
            if not url:
                continue
            for p in payloads:
                try:
                    resp = requests.post(url, headers=headers, json=p, timeout=30)
                    if resp.status_code >= 400:
                        last_err = RuntimeError(f"HTTP {resp.status_code}")
                        last_resp = resp.text[:1000]
                        continue
                    try:
                        body = resp.json()
                    except Exception:
                        body = None
                    # extract text from common shapes
                    if body and isinstance(body, dict):
                        txt = (
                            body.get('text')
                            or body.get('output')
                            or (body.get('choices')[0].get('text') if body.get('choices') else None)
                            or (body.get('results')[0].get('text') if body.get('results') else None)
                        )
                        if txt:
                            return txt if isinstance(txt, str) else str(txt)
                    # fallback to raw text
                    return resp.text
                except Exception as e:
                    last_err = e
                    continue
        raise RuntimeError(f"Groq REST attempts failed; last_err={last_err}; last_resp={last_resp}")

        main_source = sources_seen[0] if sources_seen else "https://www.sbimf.com"
        source_date = retrieved[0].get("date", datetime.now().strftime("%Y-%m-%d"))
        answer_text = self._format_answer(answer_text, main_source, source_date)

        return {
            "answer": answer_text,
            "sources": sources_seen,
            "refused": False,
            "pii": False,
            "chunks": retrieved,
        }

    def _format_answer(self, text: str, source_url: str, date_text: str) -> str:
        answer_text = text.strip()
        if not answer_text:
            answer_text = "I could not find that information in the approved sources."

        has_answer = re.search(r"^answer:", answer_text, re.IGNORECASE | re.M)
        has_source = re.search(r"^source:", answer_text, re.IGNORECASE | re.M)
        has_date = re.search(r"^last updated from sources:", answer_text, re.IGNORECASE | re.M)

        if not has_answer:
            answer_text = f"Answer: {answer_text}"
        if not has_source:
            answer_text += f"\n\nSource: {source_url}"
        if not has_date:
            answer_text += f"\n\nLast updated from sources: {date_text}"
        return answer_text

    def rebuild_index(self) -> str:
        if CHUNKS_PATH.exists():
            CHUNKS_PATH.unlink()
        if INDEX_PATH.exists():
            INDEX_PATH.unlink()
        self.chunks = []
        self._build_index_from_sources()
        return f"Index rebuilt with {len(self.chunks)} chunks."

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    @property
    def index_ready(self) -> bool:
        return self.faiss_index is not None and self.faiss_index.ntotal > 0
