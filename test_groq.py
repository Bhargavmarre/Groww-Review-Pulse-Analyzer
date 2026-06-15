from dotenv import load_dotenv
import os
import pandas as pd

load_dotenv()

from groww_pulse_app import extract_themes_groq, extract_themes_local

df = pd.read_csv(os.path.join('data', 'sample_reviews.csv'))
texts = df['text'].astype(str).tolist()

api_key = os.getenv('GROQ_API_KEY', '')
model = os.getenv('GROQ_MODEL', 'llama-3.3-70b-versatile')

print('Attempting Groq extraction (will fallback on error)...')
try:
    themes, labels = extract_themes_groq(texts, api_key=api_key, model=model, max_themes=5)
    print('Groq themes:', themes)
except Exception as e:
    print('Groq extraction failed:', e)
    themes, labels = extract_themes_local(texts, max_themes=5)
    print('Local themes:', themes)
