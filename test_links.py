import asyncio
from app.rag.crawler import WebsiteCrawler
from bs4 import BeautifulSoup

async def test():
    crawler = WebsiteCrawler(base_url='https://webideasole.com/', max_pages=10)
    page = await crawler._fetch_page_playwright('https://webideasole.com/')
    if page:
        soup = BeautifulSoup(page.content, 'html.parser')
        for a in soup.find_all('a', href=True):
            print(a['href'], a.get_text(strip=True)[:50])

asyncio.run(test())