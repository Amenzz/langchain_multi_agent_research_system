from langchain.tools import tool
import requests
from dotenv import load_dotenv
import os
from langchain_exa import ExaSearchResults
from langchain_google_genai import ChatGoogleGenerativeAI
from bs4 import BeautifulSoup
from readability import Document
import re

load_dotenv()
exa_api_key = os.getenv("EXA_API_KEY")
gemini_api_key = os.getenv("GEMINI_KEY")

exa_search = ExaSearchResults(
    exa_api_key=exa_api_key,
    k=2
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

# Tags that are almost never part of readable content
NOISE_TAGS = [
    "script", "style", "noscript", "iframe", "svg", "form",
    "nav", "header", "footer", "aside", "button", "input",
    "select", "textarea", "template", "figure", "figcaption",
]


def _clean_text(text: str) -> str:
    """Normalize whitespace and drop empty lines."""
    if not text:
        return ""
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line).strip()


def _fetch(url: str, timeout: int = 15) -> str:
    """Fetch raw HTML with sensible headers."""
    resp = requests.get(url, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    if not resp.encoding or resp.encoding.lower() == "iso-8859-1":
        resp.encoding = resp.apparent_encoding or "utf-8"
    return resp.text


def _strategy_readability(html: str) -> str:
    """Strategy 1: readability-lxml — best for articles/blog posts."""
    try:
        doc = Document(html)
        summary = doc.summary(html_partial=True)
        soup = BeautifulSoup(summary, "html.parser")
        for tag in soup.find_all(NOISE_TAGS):
            tag.decompose()
        return _clean_text(soup.get_text(separator="\n"))
    except Exception:
        return ""


def _strategy_semantic_tags(html: str) -> str:
    """Strategy 2: pull the largest <article>/<main> block."""
    try:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup.find_all(NOISE_TAGS):
            tag.decompose()
        candidates = soup.find_all(["article", "main"])
        if not candidates:
            return ""
        best = max(candidates, key=lambda c: len(c.get_text(strip=True)))
        return _clean_text(best.get_text(separator="\n"))
    except Exception:
        return ""


def _strategy_density(html: str) -> str:
    """Strategy 3: score <div>/<section>/<p> by text density."""
    try:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup.find_all(NOISE_TAGS):
            tag.decompose()

        containers = soup.find_all(["div", "section"])
        best_score, best_text = 0, ""
        for c in containers:
            paras = c.find_all("p")
            if not paras:
                continue
            text = _clean_text("\n".join(p.get_text(" ", strip=True) for p in paras))
            score = len(text) + len(paras) * 25
            if score > best_score:
                best_score, best_text = score, text
        return best_text
    except Exception:
        return ""


def _strategy_body_fallback(html: str) -> str:
    """Strategy 4: last resort — whole body text."""
    try:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup.find_all(NOISE_TAGS):
            tag.decompose()
        body = soup.body or soup
        return _clean_text(body.get_text(separator="\n"))
    except Exception:
        return ""


def _strategy_browser(url: str) -> str:
    """Strategy 5: render with a headless browser (handles JS-heavy sites)."""
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(user_agent=HEADERS["User-Agent"])
            page.goto(url, timeout=30000, wait_until="domcontentloaded")
            page.wait_for_timeout(2500)
            html = page.content()
            browser.close()

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup.find_all(NOISE_TAGS):
            tag.decompose()
        body = soup.body or soup
        return _clean_text(body.get_text(separator="\n"))
    except Exception:
        return ""


@tool
def scrape_url(url: str) -> str:
    """Scrape a URL and extract clean, readable content.

    Uses multiple extraction strategies for reliability:
    1. readability-lxml (article extraction)
    2. largest <article>/<main> block
    3. text-density scoring over <div>/<section>
    4. full-body fallback
    5. headless browser rendering (for JS-heavy sites, if Playwright is installed)

    Args:
        url: The URL to scrape.

    Returns:
        Clean readable text (truncated to ~4000 chars), or an error message.
    """
    try:
        html = _fetch(url)
    except requests.exceptions.RequestException as e:
        return f"Error fetching URL: {e}"

    if not html or len(html.strip()) < 100:
        html = ""  # allow browser fallback to try anyway

    strategies = [
        ("readability", _strategy_readability),
        ("semantic", _strategy_semantic_tags),
        ("density", _strategy_density),
        ("body", _strategy_body_fallback),
    ]

    best_text = ""
    best_name = ""

    if html:
        for name, fn in strategies:
            text = fn(html)
            if len(text) > len(best_text):
                best_text, best_name = text, name
            if len(text) >= 500:
                best_text, best_name = text, name
                break

    # If static HTML extraction didn't yield enough, try a headless browser
    if len(best_text) < 500:
        browser_text = _strategy_browser(url)
        if len(browser_text) > len(best_text):
            best_text, best_name = browser_text, "browser"

    if not best_text:
        return "Error: could not extract readable content."

    if len(best_text) > 4000:
        best_text = best_text[:4000] + "\n\n...[truncated]"

    return f"[extracted via: {best_name}]\n\n{best_text}"


@tool
def web_search(query: str) -> str:
    """Search the web for recent and reliable information on a topic."""
    try:
        results = exa_search.invoke({
            "query": query,
            "num_results": 2,
        })
    except Exception as e:
        return f"Search failed: {e}"

    out = []
    for r in results.results:
        title = getattr(r, "title", None) or "Untitled"
        url = getattr(r, "url", None) or ""
        content = getattr(r, "text", None) or ""
        out.append(
            f"Title: {title}\n"
            f"URL: {url}\n"
            f"Snippet: {content[:300]}\n"
        )
    return "\n---\n".join(out) if out else "No results found."