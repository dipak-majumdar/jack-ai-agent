import asyncio
from playwright.async_api import async_playwright

async def test():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="WebIdeaBot/1.0 (+https://webideasole.com/bot)",
            viewport={"width": 1280, "height": 720}
        )
        page = await context.new_page()
        await page.goto('https://webideasole.com/', wait_until="networkidle", timeout=30000)
        await page.wait_for_timeout(2000)
        
        # Get all links
        links = await page.evaluate("""
            () => {
                const links = [];
                document.querySelectorAll('a').forEach(a => {
                    if (a.href) {
                        links.push({
                            href: a.href,
                            text: a.innerText.trim(),
                            className: a.className
                        });
                    }
                });
                return links;
            }
        """)
        
        for link in links:
            print(link['href'], link['text'][:50], link['className'][:30])
        
        await browser.close()

asyncio.run(test())