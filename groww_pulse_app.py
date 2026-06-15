import io
import re
from datetime import datetime, timedelta
from typing import List, Tuple

import pandas as pd
import numpy as np
import streamlit as st
import os
import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


APP_TITLE = "Groww Review Pulse Analyzer"


def remove_pii(text: str) -> str:
    if not isinstance(text, str):
        return ""
    # remove emails, @usernames, ids (simple heuristics), phone-like numbers
    text = re.sub(r"\S+@\S+", "[REDACTED]", text)
    text = re.sub(r"@\w+", "[REDACTED]", text)
    text = re.sub(r"\b\d{6,}\b", "[REDACTED]", text)
    text = re.sub(r"\b\d{10}\b", "[REDACTED]", text)
    return text


def filter_recent(df: pd.DataFrame, weeks: int = 12) -> pd.DataFrame:
    cutoff = datetime.utcnow() - timedelta(weeks=weeks)
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    return df[df['date'] >= cutoff]


def extract_themes_local(texts: List[str], max_themes: int = 5) -> Tuple[List[str], List[int]]:
    # returns list of theme keywords and cluster labels
    vec = TfidfVectorizer(stop_words='english', max_features=2000)
    X = vec.fit_transform(texts)
    n_clusters = min(max_themes, max(1, int(np.sqrt(len(texts)))))
    km = KMeans(n_clusters=n_clusters, random_state=42)
    labels = km.fit_predict(X)
    # derive theme names from top terms per cluster
    order_centroids = km.cluster_centers_.argsort()[:, ::-1]
    terms = vec.get_feature_names_out()
    themes = []
    # simple sentiment lexicon
    pos_words = set(["good", "great", "love", "liked", "awesome", "fast", "easy", "helpful"])
    neg_words = set(["slow", "crash", "crashes", "bug", "login", "issue", "error", "fail", "problem"])

    for i in range(n_clusters):
        top_terms = [terms[ind] for ind in order_centroids[i, :8] if ind < len(terms)]
        # theme base name from top terms
        theme_base = " ".join(top_terms[:3])
        # estimate sentiment for cluster by term overlap
        tset = set(top_terms)
        score = 0
        score += len(tset & pos_words)
        score -= len(tset & neg_words)
        sentiment = "neutral"
        if score > 0:
            sentiment = "positive"
        elif score < 0:
            sentiment = "negative"
        theme = f"{theme_base} ({sentiment})" if theme_base else f"theme_{i} ({sentiment})"
        themes.append(theme)
    return themes, labels


def extract_themes_groq(texts: List[str], api_key: str, model: str, max_themes: int = 5) -> Tuple[List[str], List[int]]:
    """Ask Groq to extract up to `max_themes` themes and return (themes, labels_placeholder).

    labels_placeholder will be a best-effort mapping where each text is assigned the nearest theme index.
    If Groq call fails, raise an exception so caller can fallback to local method.
    """
    # Use HTTP POST to Groq REST generate endpoint. If the endpoint/schema differs,
    # this function will raise and caller should fallback to local extraction.
    import requests

    prompt_lines = [
        "You are an assistant that extracts product feedback themes from user reviews.",
        f"Return a JSON object with keys: themes (array of up to {max_themes} short theme strings),",
        "quotes (array of up to 3 representative, de-identified quotes),",
        "actions (array of up to 3 short recommended actions).",
        "Do not return any PII. Keep each string concise.",
        "Input reviews follow after this line.",
        "---",
    ]
    sample = texts[:200]
    for i, t in enumerate(sample, start=1):
        safe = t.replace('\n', ' ').strip()
        prompt_lines.append(f"{i}. {safe}")

    prompt = "\n".join(prompt_lines)

    # Try SDK first (if available) then a list of common Groq endpoints and engine paths; allow override via GROQ_API_URL
    default_urls = [
        'https://api.groq.com/v1/generate',
        'https://api.groq.ai/v1/generate',
        'https://api.groq.com/v1/completions',
        'https://api.groq.ai/v1/completions',
        f'https://api.groq.com/v1/engines/{model}/generate',
        f'https://api.groq.ai/v1/engines/{model}/generate',
        f'https://api.groq.com/v1/engines/{model}/completions',
        f'https://api.groq.ai/v1/engines/{model}/completions',
    ]
    configured = os.getenv('GROQ_API_URL')
    urls = [configured] + default_urls if configured else default_urls
    headers = {
        'Authorization': f'Bearer {api_key}',
        'Content-Type': 'application/json',
    }

    # Attempt Groq SDK (preferred) if available and api_key provided
    resp = None
    try:
        import groq
        if api_key:
            try:
                client = groq.Client(api_key=api_key)
                sdk_resp = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": "You are an assistant that extracts product feedback themes from user reviews. Return a JSON object with keys: themes, quotes, actions. Do not include any PII."},
                        {"role": "user", "content": prompt},
                    ],
                    max_completion_tokens=512,
                    temperature=0.0,
                )
                # extract text from common sdk response shapes
                try:
                    out_text = (sdk_resp.choices[0].message.content or "") if hasattr(sdk_resp.choices[0], 'message') else (sdk_resp.choices[0].text if hasattr(sdk_resp.choices[0], 'text') else str(sdk_resp))
                except Exception:
                    out_text = str(sdk_resp)
                resp = type('R', (), {'_parsed_out_text': out_text})()
            except Exception:
                resp = None
    except Exception:
        resp = None

    # If SDK did not return usable response, fall back to REST attempts
    if resp is None:
        # Try both `prompt`-style and `input`-style payloads depending on endpoint
        payloads = [
            {'model': model, 'prompt': prompt, 'max_tokens': 512},
            {'model': model, 'input': prompt, 'max_output_tokens': 512},
        ]

        last_err = None
        last_resp_text = None
        for url in urls:
            if not url:
                continue
            for p in payloads:
                try:
                    resp = requests.post(url, headers=headers, json=p, timeout=30)
                    # capture non-2xx for debug
                    if resp.status_code >= 400:
                        last_err = RuntimeError(f"HTTP {resp.status_code}")
                        last_resp_text = resp.text[:1000]
                        resp = None
                        continue
                    # success
                    try:
                        body = resp.json()
                    except Exception:
                        body = None
                    out_text = ''
                    if body:
                        if isinstance(body, dict):
                            # common response shapes
                            out_text = (
                                body.get('text')
                                or body.get('output')
                                or (body.get('choices')[0].get('text') if body.get('choices') else None)
                                or (body.get('results')[0].get('text') if body.get('results') else None)
                                or json.dumps(body)
                            )
                        else:
                            out_text = str(body)
                    else:
                        out_text = resp.text
                    resp._parsed_out_text = out_text
                    break
                except Exception as e:
                    last_err = e
                    resp = None
                    continue
            if resp is not None:
                break

        if resp is None:
            raise RuntimeError(f"All Groq endpoints failed; last error: {last_err}; last_resp: {last_resp_text}")

        out_text = getattr(resp, '_parsed_out_text', resp.text)

    # Normalize and clean model output: strip markdown code fences and common wrappers
    if isinstance(out_text, str):
        s = out_text.strip()
        # remove triple-backtick fences (```json ... ```)
        if s.startswith('```') and '```' in s[3:]:
            parts = s.split('```')
            # parts like ['', 'json\n{...}', ''] or ['```json', '\n{...}', '```']
            # find the largest middle part containing '{'
            candidate = None
            for part in parts:
                if '{' in part:
                    if candidate is None or len(part) > len(candidate):
                        candidate = part
            if candidate:
                s = candidate.strip()
        # also strip leading/trailing backticks or tildes
        s = s.strip('\n\r `~')
        out_text = s

    # Best-effort extract JSON object from model output or parse common keys
    m = None
    try:
        # If out_text already looks like JSON dict string, parse directly
        if isinstance(out_text, str):
            start = out_text.find('{')
            if start != -1:
                j = out_text[start:]
                m = json.loads(j)
    except Exception:
        m = None

    if not m:
        # try to interpret resp.json() again for structured fields
        try:
            body = resp.json()
            if isinstance(body, dict):
                # normalize into expected dict shape if possible
                if 'themes' in body:
                    m = body
                elif 'choices' in body and isinstance(body['choices'], list):
                    text = body['choices'][0].get('text') or body['choices'][0].get('message', {}).get('content')
                    if text:
                        start = text.find('{')
                        if start != -1:
                            m = json.loads(text[start:])
                elif 'results' in body and isinstance(body['results'], list):
                    txt = body['results'][0].get('text') or body['results'][0].get('output')
                    if isinstance(txt, str):
                        start = txt.find('{')
                        if start != -1:
                            m = json.loads(txt[start:])
        except Exception:
            m = None

    if not m:
        raise RuntimeError('Unable to parse Groq response as JSON or expected structure')

    themes = m.get('themes', [])[:max_themes]
    # create simple labels by assigning each text to the first theme it mentions (heuristic)
    labels = []
    lowered_themes = [t.lower() for t in themes]
    for t in texts:
        lt = t.lower()
        assigned = -1
        for idx, th in enumerate(lowered_themes):
            if not th:
                continue
            if any(word in lt for word in th.split()[:2]):
                assigned = idx
                break
        labels.append(assigned if assigned >= 0 else 0)

    return themes, labels


def extract_themes_embeddings(texts: List[str], max_themes: int = 5, model_name: str = 'all-MiniLM-L6-v2') -> Tuple[List[str], List[int]]:
    """Use sentence-transformers embeddings + agglomerative clustering, then label via TF-IDF top terms."""
    if SentenceTransformer is None:
        raise RuntimeError('sentence-transformers not available in the environment')

    embedder = SentenceTransformer(model_name)
    embeddings = embedder.encode(texts, show_progress_bar=False)
    # choose number of clusters
    n_clusters = min(max_themes, max(1, int(np.sqrt(len(texts)))))
    km = KMeans(n_clusters=n_clusters, random_state=42)
    labels = km.fit_predict(embeddings)

    # label clusters using TF-IDF top terms
    vec = TfidfVectorizer(stop_words='english', max_features=2000)
    X = vec.fit_transform(texts)
    terms = vec.get_feature_names_out()
    # compute centroid in tf-idf space per cluster
    themes = []
    for i in range(n_clusters):
        idxs = [j for j, lbl in enumerate(labels) if lbl == i]
        if not idxs:
            themes.append(f"theme_{i}")
            continue
        sub = X[idxs].mean(axis=0)
        order = np.argsort(np.asarray(sub).ravel())[::-1]
        top_terms = [terms[k] for k in order[:3] if k < len(terms)]
        theme = " ".join(top_terms[:3])
        themes.append(theme or f"theme_{i}")

    return themes, labels


def pick_representative_quotes(texts: List[str], labels: List[int], themes: List[str], top_n: int = 3) -> List[str]:
    quotes = []
    df = pd.DataFrame({'text': texts, 'label': labels})
    # simple sentiment lexicons for quote selection
    pos_words = set(["good", "great", "love", "liked", "awesome", "fast", "easy"])
    neg_words = set(["slow", "crash", "crashes", "bug", "login", "issue", "error", "fail", "problem"])

    # score each text
    def sentiment_score(s: str) -> int:
        s = s.lower()
        words = set(re.findall(r"\w+", s))
        return len(words & pos_words) - len(words & neg_words)

    df['sentiment'] = df['text'].astype(str).map(sentiment_score)

    # prefer diversity: pick one negative, one neutral, one positive when possible
    negs = df[df['sentiment'] < 0].sort_values(by='text', key=lambda s: s.str.len(), ascending=False)['text'].tolist()
    neutrals = df[df['sentiment'] == 0].sort_values(by='text', key=lambda s: s.str.len(), ascending=False)['text'].tolist()
    poss = df[df['sentiment'] > 0].sort_values(by='text', key=lambda s: s.str.len(), ascending=False)['text'].tolist()

    for candidate in (negs + neutrals + poss):
        cleaned = remove_pii(candidate).strip()
        if cleaned and cleaned not in quotes:
            quotes.append(cleaned)
        if len(quotes) >= top_n:
            break

    # fallback to longest texts if still short
    if len(quotes) < top_n:
        all_texts = df['text'].astype(str).tolist()
        for t in sorted(all_texts, key=lambda s: len(s), reverse=True):
            c = remove_pii(t).strip()
            if c and c not in quotes:
                quotes.append(c)
            if len(quotes) >= top_n:
                break

    while len(quotes) < top_n:
        quotes.append("[No representative quote]")
    return quotes[:top_n]


def generate_actions(themes: List[str], top_n: int = 3) -> List[str]:
    actions = []
    # map common keywords to concrete actions
    mapping = {
        'crash': 'Fix crash; add crash telemetry and regression tests.',
        'login': 'Investigate auth flows; improve error messages and retry logic.',
        'slow': 'Profile app performance; prioritise navigation speed fixes.',
        'filter': 'Add missing filters and improve UI discoverability.',
        'onboard': 'Improve onboarding prompts and tooltips for new users.',
    }
    for t in themes[:top_n]:
        lower = t.lower()
        chosen = None
        for k, v in mapping.items():
            if k in lower:
                chosen = v
                break
        if not chosen:
            # generic action
            key = t.split()[0] if t else 'issue'
            chosen = f"Investigate {key} frequency and root cause; propose fixes." 
        actions.append(chosen)
    # make them actionable and unique
    if len(actions) < top_n:
        base = [
            "Prioritise top product fixes in backlog.",
            "Improve onboarding/helpflow for affected users.",
            "Communicate clarifications in release notes.",
        ]
        for b in base:
            if len(actions) >= top_n:
                break
            if b not in actions:
                actions.append(b)
    return actions[:top_n]


def build_weekly_note(week_range: str, themes: List[str], quotes: List[str], actions: List[str]) -> str:
    # Compose the Weekly Product Pulse with strict brevity
    lines = []
    lines.append("Weekly Product Pulse")
    lines.append(f"Period: {week_range}")
    lines.append("")
    lines.append("Top Themes:")
    for i, t in enumerate(themes[:3], start=1):
        lines.append(f"{i}. {t}")
    lines.append("")
    lines.append("Representative Quotes:")
    for q in quotes:
        lines.append(f"- {q}")
    lines.append("")
    lines.append("Recommended Actions:")
    for i, a in enumerate(actions, start=1):
        lines.append(f"{i}. {a}")
    body = "\n".join(lines)
    # enforce <= 250 words
    words = body.split()
    if len(words) > 250:
        body = " ".join(words[:250]) + "..."
    return body


def build_email_draft(week_range: str, themes: List[str], actions: List[str]) -> Tuple[str, str]:
    subject = f"Weekly Product Pulse — {week_range}"
    body_lines = [f"Summary for {week_range}:"]
    for i, t in enumerate(themes[:3], start=1):
        body_lines.append(f"{i}. {t}")
    body_lines.append("")
    body_lines.append("Recommended actions:")
    for i, a in enumerate(actions, start=1):
        body_lines.append(f"{i}. {a}")
    body = "\n".join(body_lines)
    words = body.split()
    if len(words) > 250:
        body = " ".join(words[:250]) + "..."
    return subject, body


def make_pdf(text: str) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    width, height = letter
    margin = 40
    y = height - margin
    for line in text.split('\n'):
        if y < margin:
            c.showPage()
            y = height - margin
        c.setFont("Helvetica", 10)
        c.drawString(margin, y, line[:200])
        y -= 14
    c.save()
    buf.seek(0)
    return buf.read()


def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="📈", layout="centered")
    st.title(APP_TITLE)

    uploaded = st.file_uploader("Upload reviews CSV", type=["csv"], help="Columns: rating,title,text,date")

    weeks = st.slider("Weeks to include", min_value=8, max_value=12, value=12)
    max_themes = st.slider("Maximum themes", min_value=1, max_value=5, value=5)

    if uploaded is None:
        st.info("Upload a CSV file containing reviews with columns: rating,title,text,date")
        return

    df = pd.read_csv(uploaded)
    for col in ['rating', 'title', 'text', 'date']:
        if col not in df.columns:
            st.error(f"Missing required column: {col}")
            return

    df = df[['rating', 'title', 'text', 'date']].dropna(subset=['text'])
    df['text'] = df['text'].astype(str).map(remove_pii)

    recent = filter_recent(df, weeks=weeks)
    st.write(f"Loaded {len(df)} reviews — {len(recent)} in last {weeks} weeks")

    if recent.empty:
        st.warning("No recent reviews found for the selected window.")
        return

    texts = recent['text'].tolist()
    method = st.radio("Extraction method", options=["TF-IDF + KMeans (fast)", "Embeddings + Clustering (recommended)", "Groq (LLM)"]) 

    themes = []
    labels = []

    if method == "Groq (LLM)":
        api_key = os.getenv("GROQ_API_KEY", "")
        model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        if not api_key:
            st.warning("Groq API key not found in environment; falling back to local extraction.")
            try:
                themes, labels = extract_themes_local(texts, max_themes=max_themes)
            except Exception as exc:
                st.error(f"Local theme extraction failed: {exc}")
                return
        else:
            try:
                with st.spinner("Extracting themes with Groq..."):
                    themes, labels = extract_themes_groq(texts, api_key=api_key, model=model, max_themes=max_themes)
            except Exception as exc:
                st.warning(f"Groq extraction failed ({exc}); falling back to local extraction.")
                try:
                    themes, labels = extract_themes_local(texts, max_themes=max_themes)
                except Exception as exc2:
                    st.error(f"Local theme extraction failed: {exc2}")
                    return
    elif method == "Embeddings + Clustering (recommended)":
        try:
            themes, labels = extract_themes_embeddings(texts, max_themes=max_themes)
        except Exception as exc:
            st.warning(f"Embeddings extractor failed ({exc}); falling back to TF-IDF KMeans.")
            try:
                themes, labels = extract_themes_local(texts, max_themes=max_themes)
            except Exception as exc2:
                st.error(f"Local theme extraction failed: {exc2}")
                return
    else:
        try:
            themes, labels = extract_themes_local(texts, max_themes=max_themes)
        except Exception as exc:
            st.error(f"Theme extraction failed: {exc}")
            return

    # rank themes by cluster size
    import collections

    counts = collections.Counter(labels)
    ranked = [t for _, t in sorted(((counts[i], themes[i]) for i in range(len(themes))), reverse=True)]

    top_themes = ranked[:5]
    rep_quotes = pick_representative_quotes(texts, labels, themes, top_n=3)
    actions = generate_actions(top_themes, top_n=3)

    week_start = (datetime.utcnow() - timedelta(weeks=weeks)).date()
    week_end = datetime.utcnow().date()
    week_range = f"{week_start.isoformat()} to {week_end.isoformat()}"

    weekly_note = build_weekly_note(week_range, top_themes, rep_quotes, actions)
    subject, email_body = build_email_draft(week_range, top_themes, actions)

    st.markdown("### Weekly Product Pulse")
    st.text_area("Pulse (preview)", weekly_note, height=300)

    # export files
    if st.button("Generate files"):
        st.success("Generated weekly note and email draft.")
        # save markdowns to memory
        weekly_md = weekly_note
        email_md = f"Subject: {subject}\n\n{email_body}"
        pdf_bytes = make_pdf(weekly_note)

        st.download_button("Download weekly_note.md", weekly_md, file_name="weekly_note.md", mime="text/markdown")
        st.download_button("Download email_draft.md", email_md, file_name="email_draft.md", mime="text/markdown")
        st.download_button("Download PDF", pdf_bytes, file_name="weekly_note.pdf", mime="application/pdf")


if __name__ == "__main__":
    main()
