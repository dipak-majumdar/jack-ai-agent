import asyncio
from app.rag.crawler import WebsiteCrawler

async def test():
    crawler = WebsiteCrawler(base_url='https://webideasole.com/', max_pages=10)
    pages = await crawler.crawl()
    for p in pages:
        content = p.content.lower()
        for keyword in ['address', 'jadavpur', 'mallick', 'office', 'location']:
            if keyword in content:
                idx = content.find(keyword)
                print(f'URL: {p.url}')
                print(f'Found "{keyword}" at {idx}: {content[max(0,idx-50):idx+100]}')
                print()

asyncio.run(test())