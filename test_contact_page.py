import asyncio
from app.rag.crawler import WebsiteCrawler

async def test():
    crawler = WebsiteCrawler(base_url='https://webideasole.com/', max_pages=10)
    
    # Try to crawl the contact page directly
    page = await crawler._fetch_page_playwright('https://webideasole.com/contact/')
    if page:
        print(f'URL: {page.url}')
        print(f'Title: {page.title}')
        print(f'Content length: {len(page.content)}')
        print(f'Fetch method: {page.metadata.get("fetch_method")}')
        print()
        print('Content:')
        print(page.content[:5000])
    else:
        print('Failed to fetch contact page')

asyncio.run(test())