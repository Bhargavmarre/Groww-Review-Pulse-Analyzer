from dotenv import load_dotenv
import os
load_dotenv()
print('GROQ_API_KEY present:', bool(os.getenv('GROQ_API_KEY')))
print('GROQ_API_URL present:', bool(os.getenv('GROQ_API_URL')))
try:
    import groq
    print('groq import OK; Client attr:', hasattr(groq, 'Client'))
    try:
        client = groq.Client(api_key=os.getenv('GROQ_API_KEY'))
        print('Client created')
        try:
            resp = client.chat.completions.create(model=os.getenv('GROQ_MODEL'), messages=[{'role':'system','content':'test'},{'role':'user','content':'Hello'}], max_completion_tokens=10, temperature=0.0)
            print('SDK call success; repr(resp) starts with:', repr(resp)[:200])
        except Exception as e:
            print('SDK call error:', repr(e))
    except Exception as e:
        print('Client init error:', repr(e))
except Exception as e:
    print('groq import error:', repr(e))

import requests
url = os.getenv('GROQ_API_URL')
if url:
    try:
        r = requests.post(url, headers={'Authorization': 'Bearer ' + os.getenv('GROQ_API_KEY',''), 'Content-Type':'application/json'}, json={'model': os.getenv('GROQ_MODEL'),'prompt':'test'}, timeout=10)
        print('REST POST', url, '->', r.status_code)
        print('body snippet:', r.text[:800])
    except Exception as e:
        print('REST POST error:', repr(e))
else:
    print('No GROQ_API_URL to test REST')
