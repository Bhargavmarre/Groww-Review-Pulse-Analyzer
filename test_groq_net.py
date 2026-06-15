import socket, requests, os
hosts = ['api.groq.ai','api.groq.com']
for h in hosts:
    try:
        ip = socket.gethostbyname(h)
        print(h, 'RESOLVES', ip)
    except Exception as e:
        print(h, 'DNS_FAIL', e)
    for path in ['/v1/generate','/v1/completions','/']:
        url = f'https://{h}{path}'
        try:
            r = requests.post(url, headers={'Authorization':f"Bearer {os.getenv('GROQ_API_KEY','')}", 'Content-Type':'application/json'}, json={'model':os.getenv('GROQ_MODEL','')}, timeout=10)
            print('POST', url, '->', r.status_code)
            text = r.text
            print(text[:400])
        except Exception as e:
            print('POST', url, 'ERR', e)
