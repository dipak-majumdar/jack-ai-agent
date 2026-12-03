import asyncio
import httpx

async def test():
    async with httpx.AsyncClient(base_url='http://127.0.0.1:8001', timeout=120.0) as client:
        r = await client.post('/api/v1/conversations')
        data = r.json()
        conv_id = data['conversation']['id']
        token = data['session_token']
        headers = {'Authorization': 'Bearer ' + token}
        
        queries = [
            'what is your office address?',
            'where is your office located?',
            'where are you located?',
        ]
        
        for query in queries:
            r = await client.post(
                f'/api/v1/conversations/{conv_id}/messages',
                json={'message': query, 'client_message_id': 'test-' + query[:10]},
                headers=headers,
            )
            if r.status_code == 201:
                resp = r.json()
                print('Q:', query)
                answer = resp['answer'][:300].encode('ascii', 'replace').decode('ascii')
                print('A:', answer)
                print('Sources:', len(resp.get('sources', [])))
                print('---')

asyncio.run(test())