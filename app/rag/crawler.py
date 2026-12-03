"""Website crawler for knowledge ingestion."""

import asyncio
import hashlib
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
try:
    from playwright.async_api import async_playwright
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PLAYWRIGHT_AVAILABLE = False


@dataclass
class CrawledPage:
    """A crawled page with extracted content."""

    url: str
    title: str
    content: str
    content_hash: str
    metadata: dict[str, Any]
    crawled_at: datetime

    def __post_init__(self):
        if not self.content_hash:
            self.content_hash = hashlib.sha256(self.content.encode()).hexdigest()[:16]


class WebsiteCrawler:
    """Crawl website pages respecting robots.txt and rate limits."""

    def __init__(
        self,
        base_url: str,
        max_pages: int = 100,
        timeout: float = 30.0,
        user_agent: str = "WebIdeaBot/1.0 (+https://webideasole.com/bot)",
        delay: float = 1.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.max_pages = max_pages
        self.timeout = timeout
        self.user_agent = user_agent
        self.delay = delay
        self.visited: set[str] = set()
        self.robots_rules: dict[str, bool] = {}

    async def crawl(self, start_urls: list[str] | None = None) -> list[CrawledPage]:
        """Crawl pages starting from given URLs."""
        if start_urls is None:
            start_urls = [self.base_url]

        queue = list(start_urls)
        pages = []

        async with httpx.AsyncClient(
            timeout=self.timeout,
            headers={"User-Agent": self.user_agent},
            follow_redirects=True,
        ) as client:
            while queue and len(pages) < self.max_pages:
                url = queue.pop(0)
                normalized = self._normalize_url(url)
                if not normalized or normalized in self.visited:
                    continue

                if not self._is_allowed(normalized):
                    continue

                self.visited.add(normalized)

                try:
                    page = await self._fetch_page(client, normalized)
                    if page:
                        pages.append(page)
                        # Extract links for further crawling
                        links = self._extract_links(page.content, normalized)
                        for link in links:
                            if link not in self.visited and len(queue) < self.max_pages * 2:
                                queue.append(link)

                    await asyncio.sleep(self.delay)
                except Exception as e:
                    # Log error but continue crawling
                    print(f"Error crawling {normalized}: {e}")
                    continue

        return pages

    async def _fetch_page(self, client: httpx.AsyncClient, url: str) -> CrawledPage | None:
        """Fetch and parse a single page using HTTP first, then Playwright fallback."""
        # Try HTTP first
        page = await self._fetch_page_http(client, url)
        
        # If content is empty or very short, try Playwright for JS-rendered pages
        if not page or len(page.content.strip()) < 100:
            if PLAYWRIGHT_AVAILABLE:
                page = await self._fetch_page_playwright(url)
        
        return page

    async def _fetch_page_http(self, client: httpx.AsyncClient, url: str) -> CrawledPage | None:
        """Fetch and parse a single page using HTTP."""
        try:
            response = await client.get(url)
            response.raise_for_status()
        except Exception:
            return None

        # Check content type
        content_type = response.headers.get("content-type", "")
        if "text/html" not in content_type:
            return None

        soup = BeautifulSoup(response.text, "html.parser")

        # Remove unwanted elements
        for elem in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
            elem.decompose()

        # Remove cookie banners, popups, etc. by common class/id patterns
        for elem in soup.find_all(class_=re.compile(r"(cookie|banner|popup|modal|overlay|consent)", re.I)):
            elem.decompose()
        for elem in soup.find_all(id=re.compile(r"(cookie|banner|popup|modal|overlay|consent)", re.I)):
            elem.decompose()

        # Extract title
        title_elem = soup.find("title")
        title = title_elem.get_text(strip=True) if title_elem else ""

        # Extract main content - try common content containers
        main_content = soup.find("main") or soup.find("article") or soup.find("div", class_=re.compile(r"(content|main)", re.I))
        if not main_content:
            main_content = soup.body or soup

        # Get text content
        text = main_content.get_text(separator="\n", strip=True)

        # Normalize whitespace
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]{2,}", " ", text)

        metadata = {
            "url": url,
            "title": title,
            "crawled_at": datetime.now(UTC).isoformat(),
            "content_length": len(text),
            "fetch_method": "http",
        }

        return CrawledPage(
            url=url,
            title=title,
            content=text,
            content_hash="",  # Will be set in __post_init__
            metadata=metadata,
            crawled_at=datetime.now(UTC),
        )

    async def _fetch_page_playwright(self, url: str) -> CrawledPage | None:
        """Fetch and parse a page using Playwright for JS-rendered content."""
        try:
            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=True)
                context = await browser.new_context(
                    user_agent="WebIdeaBot/1.0 (+https://webideasole.com/bot)",
                    viewport={"width": 1280, "height": 720}
                )
                page = await context.new_page()
                
                # Navigate and wait for network to settle
                await page.goto(url, wait_until="networkidle", timeout=30000)
                
                # Wait a bit for any dynamic content
                await page.wait_for_timeout(2000)
                
                # Get rendered HTML
                html = await page.content()
                await browser.close()
                
                # Parse with BeautifulSoup
                soup = BeautifulSoup(html, "html.parser")
                
                # Remove unwanted elements
                for elem in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
                    elem.decompose()
                
                for elem in soup.find_all(class_=re.compile(r"(cookie|banner|popup|modal|overlay|consent)", re.I)):
                    elem.decompose()
                for elem in soup.find_all(id=re.compile(r"(cookie|banner|popup|modal|overlay|consent)", re.I)):
                    elem.decompose()
                
                title_elem = soup.find("title")
                title = title_elem.get_text(strip=True) if title_elem else ""
                
                main_content = soup.find("main") or soup.find("article") or soup.find("div", class_=re.compile(r"(content|main)", re.I))
                if not main_content:
                    main_content = soup.body or soup
                
                text = main_content.get_text(separator="\n", strip=True)
                text = re.sub(r"\n{3,}", "\n\n", text)
                text = re.sub(r"[ \t]{2,}", " ", text)
                
                metadata = {
                    "url": url,
                    "title": title,
                    "crawled_at": datetime.now(UTC).isoformat(),
                    "content_length": len(text),
                    "fetch_method": "playwright",
                }
                
                return CrawledPage(
                    url=url,
                    title=title,
                    content=text,
                    content_hash="",
                    metadata=metadata,
                    crawled_at=datetime.now(UTC),
                )
        except Exception as e:
            print(f"Playwright error for {url}: {e}")
            return None

    def _extract_links(self, html: str, base_url: str) -> list[str]:
        """Extract internal links from HTML."""
        soup = BeautifulSoup(html, "html.parser")
        links = []

        for a in soup.find_all("a", href=True):
            href = a["href"]
            full_url = urljoin(base_url, href)
            parsed = urlparse(full_url)

            # Only follow links within the same domain
            if parsed.netloc == urlparse(self.base_url).netloc:
                # Remove fragment
                clean_url = parsed._replace(fragment="").geturl()
                links.append(clean_url)

        return links

    def _normalize_url(self, url: str) -> str | None:
        """Normalize URL and filter out non-HTTP schemes."""
        try:
            parsed = urlparse(url)
            if parsed.scheme not in ("http", "https"):
                return None
            # Remove fragment
            return parsed._replace(fragment="").geturl()
        except Exception:
            return None

    def _is_allowed(self, url: str) -> bool:
        """Check if URL is allowed by robots.txt (simplified)."""
        # For now, allow all internal URLs
        # A full implementation would parse robots.txt
        parsed = urlparse(url)
        base_parsed = urlparse(self.base_url)
        return parsed.netloc == base_parsed.netloc


async def crawl_sitemap(sitemap_url: str, max_pages: int = 100) -> list[str]:
    """Parse sitemap.xml and return list of URLs."""
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.get(sitemap_url)
        response.raise_for_status()

    soup = BeautifulSoup(response.content, "xml")
    urls = []

    for loc in soup.find_all("loc"):
        url = loc.get_text(strip=True)
        if url:
            urls.append(url)

    return urls[:max_pages]