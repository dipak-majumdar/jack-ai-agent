import asyncio
from app.rag.crawler import WebsiteCrawler

async def test():
    crawler = WebsiteCrawler(base_url='https://webideasole.com/', max_pages=5)
    pages = await crawler.crawl()
    for p in pages:
        content = p.content.lower()
        for keyword in ['address', 'kolkata', 'jadavpur', 'mallick', 'office', 'location', 'contact']:
            if keyword in content:
                idx = content.find(keyword)
                print(f'Found "{keyword}" at {idx}: {content[max(0,idx-50):idx+100]}')
                print()

asyncio.run(test())