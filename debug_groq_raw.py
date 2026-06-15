from dotenv import load_dotenv
import os, json
import pandas as pd

load_dotenv()

from groww_pulse_app import remove_pii

# load sample texts
csv_path = os.path.join('data', 'sample_reviews.csv')
df = pd.read_csv(csv_path)
texts = df['text'].astype(str).tolist()[:50]

prompt_lines = [
    "You are an assistant that extracts product feedback themes from user reviews.",
    "Return a JSON object with keys: themes (array of up to 5 short theme strings),",
    "quotes (array of up to 3 representative, de-identified quotes),",
    "actions (array of up to 3 short recommended actions).",
    "Do not return any PII. Keep each string concise.",
    "Input reviews follow after this line.",
    "---",
]
for i,t in enumerate(texts, start=1):
    s = remove_pii(t).replace('\n',' ').strip()
    prompt_lines.append(f"{i}. {s}")

prompt = '\n'.join(prompt_lines)

print('Using GROQ_MODEL=', os.getenv('GROQ_MODEL'))

try:
    import groq
except Exception as e:
    print('groq import failed:', e)
    raise

api_key = os.getenv('GROQ_API_KEY')
if not api_key:
    print('No GROQ_API_KEY in environment')
    raise SystemExit(1)

client = groq.Client(api_key=api_key)
model = os.getenv('GROQ_MODEL') or 'llama-3.3-70b-versatile'

print('Calling Groq SDK...')
resp = client.chat.completions.create(
    model=model,
    messages=[{'role':'system','content':'You are an assistant that extracts product feedback themes from user reviews. Return JSON with keys: themes, quotes, actions.'},{'role':'user','content':prompt}],
    max_completion_tokens=1024,
    temperature=0.0,
)

print('=== repr(resp) ===')
print(repr(resp))
print('\n=== Full dict (if available) ===')
try:
    import dataclasses
    if hasattr(resp, '__dict__'):
        print(json.dumps(resp.__dict__, default=str, indent=2)[:10000])
except Exception:
    pass

print('\n=== choices extraction ===')
try:
    c = resp.choices[0]
    print('choice repr:', repr(c))
    try:
        print('\n-- message.content --\n')
        print(c.message.content)
    except Exception:
        print('\n-- text --\n')
        print(getattr(c, 'text', None))
except Exception as e:
    print('Could not extract choices:', e)

print('\nDone')
