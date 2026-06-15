from dotenv import load_dotenv
import os
import pandas as pd

load_dotenv()

from groww_pulse_app import (
    remove_pii,
    filter_recent,
    extract_themes_local,
    extract_themes_embeddings,
    extract_themes_groq,
    pick_representative_quotes,
    generate_actions,
    build_weekly_note,
    build_email_draft,
    make_pdf,
)

print('Starting smoke test...')

csv_path = os.path.join('data', 'sample_reviews.csv')
df = pd.read_csv(csv_path)
df = df[['rating','title','text','date']].dropna(subset=['text'])
df['text'] = df['text'].astype(str).map(remove_pii)
texts = df['text'].tolist()
print('Review count:', len(texts))
print('Sample first review:', texts[0][:120])

recent = filter_recent(df, weeks=12)
print('Recent reviews:', len(recent))
texts_recent = recent['text'].tolist()

themes_local, labels_local = extract_themes_local(texts_recent, max_themes=5)
print('Local themes:', themes_local)
print('Local labels example:', labels_local[:5])

try:
    themes_embed, labels_embed = extract_themes_embeddings(texts_recent, max_themes=5)
    print('Embeddings themes:', themes_embed)
except Exception as e:
    print('Embeddings extraction error:', e)
    themes_embed, labels_embed = [], []

api_key = os.getenv('GROQ_API_KEY', '')
model = os.getenv('GROQ_MODEL', 'llama-3.3-70b-versatile')
if api_key:
    try:
        themes_groq, labels_groq = extract_themes_groq(texts_recent, api_key=api_key, model=model, max_themes=5)
        print('Groq themes:', themes_groq)
    except Exception as e:
        print('Groq extraction failed:', e)
else:
    print('No GROQ_API_KEY set; skipping Groq extraction')

quotes = pick_representative_quotes(texts_recent, labels_local, themes_local, top_n=3)
print('Quotes:', quotes)
actions = generate_actions(themes_local, top_n=3)
print('Actions:', actions)

week_range = '2026-01-01 to 2026-01-08'
weekly_note = build_weekly_note(week_range, themes_local[:3], quotes, actions)
subject, email_body = build_email_draft(week_range, themes_local[:3], actions)
print('\nWeekly note:\n', weekly_note)
print('\nEmail subject:', subject)
print('Email body:\n', email_body)

pdf_bytes = make_pdf(weekly_note)
print('PDF bytes length:', len(pdf_bytes))
with open('smoke_test_weekly_note.md', 'w', encoding='utf-8') as f:
    f.write(weekly_note)
with open('smoke_test_email_draft.md', 'w', encoding='utf-8') as f:
    f.write(f'# {subject}\n\n{email_body}')
with open('smoke_test_weekly_note.pdf', 'wb') as f:
    f.write(pdf_bytes)
print('Export files written: smoke_test_weekly_note.md, smoke_test_email_draft.md, smoke_test_weekly_note.pdf')
