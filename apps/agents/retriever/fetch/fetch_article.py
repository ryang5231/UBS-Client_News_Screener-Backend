# import re
# from datetime import datetime, timezone
# from urllib.parse import parse_qs, urlparse
# import logging

# import ftfy  # pip install ftfy
# import requests
# from bs4 import BeautifulSoup, Comment
# from dateutil import parser as dtp
# from googlenewsdecoder import gnewsdecoder
# from newspaper import Article
# from readability import Document

# # -------------------------
# # Logging
# # -------------------------
# logging.basicConfig(level=logging.INFO)
# logging.getLogger("httpx").setLevel(logging.WARNING)
# logger = logging.getLogger(__name__)


# def _fix_encoding(s: str) -> str:
#     """Fix common mojibake (weird chars like â€™ → ’)."""
#     return ftfy.fix_text(s or "").strip()


# def _resolve_final_url(link: str, user_agent: str, timeout: int) -> tuple[str, str]:
#     """
#     Return (final_url, html).

#     Keep this minimal:
#       - If it's a Google News link, try googlenewsdecoder and just return the decoded URL (no fetch here).
#       - Else if it has ?url=, return that (no fetch).
#       - Else return the original link.

#     We'll do the actual fetching in fetch_and_parse with better headers & fallbacks.
#     """
#     # logger.debug("[Retriever-Fetch] Resolve input: %s", link)
#     pu = urlparse(link)
#     is_gnews = "news.google.com" in (pu.netloc or "")

#     if is_gnews:
#         try:
#             decoded = gnewsdecoder(link, interval=1)
#             if decoded.get("status") and decoded.get("decoded_url"):
#                 real = decoded["decoded_url"]
#                 logger.debug("[Retriever-Fetch] Resolve googlenewsdecoder -> %s", real)
#                 return real, ""  # return just the URL, defer fetch
#             else:
#                 logger.debug(
#                     "[Retriever-Fetch] Resolve decoder failed: %s",
#                     decoded.get("message"),
#                 )
#                 pass
#         except Exception as e:
#             logger.debug(
#                 "[Retriever-Fetch] Resolve decoder exception: %s", e, exc_info=True
#             )
#             pass

#         # 2) Fallback: ?url= param if present
#         qs = parse_qs(pu.query or "")
#         qurl = qs.get("url", [None])[0]
#         if qurl:
#             logger.debug("[Retriever-Fetch] Resolve using ?url= param: %s", qurl)
#             return qurl, ""

#     # 3) Not a Google News link → just return it
#     return link, ""


# def _iso_utc(dt) -> str:
#     if not dt:
#         return ""
#     if isinstance(dt, datetime):
#         if dt.tzinfo is None:
#             dt = dt.replace(tzinfo=timezone.utc)
#         return dt.astimezone(timezone.utc).isoformat()
#     try:
#         return dtp.parse(str(dt)).astimezone(timezone.utc).isoformat()
#     except Exception:
#         return ""


# def _source_from_url(url: str) -> str:
#     try:
#         return urlparse(url).netloc or ""
#     except Exception:
#         return ""


# def _clean_text(text: str) -> str:
#     text = (text or "").strip()
#     text = re.sub(r"\s+\n", "\n", text)
#     text = re.sub(r"\n{3,}", "\n\n", text)
#     text = re.sub(r"[ \t]{2,}", " ", text)
#     return text.strip()


# def _get_headers(user_agent: str) -> dict:
#     return {
#         "User-Agent": user_agent,
#         "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
#         "Accept-Language": "en-US,en;q=0.9",
#         "Referer": "https://news.google.com/",
#         "Cache-Control": "no-cache",
#     }


# def _amp_candidates(url: str) -> list[str]:
#     """Generate a few AMP variants for stubborn publishers."""
#     host = _source_from_url(url)
#     cands = []
#     if "nytimes.com" in host:
#         if url.endswith(".html") and not url.endswith(".amp.html"):
#             cands.append(url.replace(".html", ".amp.html"))
#         if not url.rstrip("/").endswith("/amp"):
#             cands.append(url.rstrip("/") + "/amp")
#     if "washingtonpost.com" in host:
#         if "outputType=amp" not in url:
#             sep = "&" if "?" in url else "?"
#             cands.append(url + f"{sep}outputType=amp")
#         if not url.rstrip("/").endswith("/amp"):
#             cands.append(url.rstrip("/") + "/amp")
#     # generic
#     if not url.rstrip("/").endswith("/amp"):
#         cands.append(url.rstrip("/") + "/amp")
#     return cands


# def _fetch_html(url: str, user_agent: str, timeout: int) -> tuple[str, str]:
#     headers = _get_headers(user_agent)
#     # logger.debug("[Retriever-Fetch] GET %s", url)
#     r = requests.get(url, headers=headers, timeout=timeout, allow_redirects=True)
#     r.raise_for_status()
#     return r.url, r.text or ""


# def _readability_extract(html: str) -> tuple[str, str]:
#     try:
#         doc = Document(html)
#         title = doc.short_title() or ""
#         article_html = doc.summary(html_partial=True)
#         soup = BeautifulSoup(article_html, "lxml")
#         for tag in soup(
#             ["script", "style", "noscript", "iframe", "header", "footer", "form"]
#         ):
#             tag.decompose()
#         for c in soup.find_all(string=lambda s: isinstance(s, Comment)):
#             c.extract()
#         parts = []
#         for p in soup.find_all(["p", "h2", "h3", "li"]):
#             txt = p.get_text(" ", strip=True)
#             if txt and len(txt) > 1:
#                 parts.append(txt)
#         content = _clean_text("\n\n".join(parts))
#         return title.strip(), content
#     except Exception:
#         return "", ""


# def fetch_and_parse(url: str, user_agent: str, timeout: int = 15, debug: bool = False):
#     """
#     Steps:
#       1) Resolve Google News -> publisher URL (we only get the URL, no HTML).
#       2) Fetch publisher HTML with realistic headers.
#       3) Parse via Newspaper -> Readability -> <p> fallback.
#       4) If initial GET fails (403/timeout), try AMP variants (NYT/WaPo/generic).
#       5) Drop empty/invalid articles (Untitled/MSN/no content).
#     """
#     final_url, html = _resolve_final_url(url, user_agent, timeout)
#     src = _source_from_url(final_url)
#     logger.debug("[Retriever-Fetch] input=%s, resolved=%s, src=%s", url, final_url, src)

#     # 1) GET the publisher page if we don't already have HTML
#     if not html:
#         try:
#             final_url, html = _fetch_html(final_url, user_agent, timeout)
#             logger.debug("[Retriever-Fetch] OK %s (len=%d)", final_url, len(html))

#             if "msn.com" in final_url:
#                 soup = BeautifulSoup(html, "lxml")
#                 canonical = soup.find("link", rel="canonical")
#                 og_url = soup.find("meta", {"property": "og:url"})
#                 real = None
#                 if canonical and canonical.get("href"):
#                     real = canonical["href"]
#                 elif og_url and og_url.get("content"):
#                     real = og_url["content"]

#                 if not real or "msn.com" in real:
#                     logger.debug(
#                         "[Retriever-Fetch] WARN msn - dropping MSN-only wrapper: %s",
#                         final_url,
#                     )
#                     return None
#         except requests.HTTPError as e:
#             logger.debug(
#                 "[Retriever-Fetch] HTTPError %d for %s",
#                 e.response.status_code,
#                 final_url,
#             )
#         except requests.RequestException as e:
#             logger.debug("[Retriever-Fetch] RequestException: %s", e, exc_info=True)

#     # 2) If we still don't have usable HTML, try AMP variants
#     if not html or len(html) < 800:
#         for cand in _amp_candidates(final_url):
#             try:
#                 u2, h2 = _fetch_html(cand, user_agent, timeout)
#                 if len(h2) > len(html):
#                     final_url, html = u2, h2
#                     logger.debug("[Retriever-Fetch] AMP used %s (len=%d)", u2, len(h2))
#                     break
#             except Exception as e:
#                 logger.debug(
#                     "[Retriever-Fetch] AMP fail %s: %s", cand, e, exc_info=True
#                 )

#     # 3) Newspaper parse
#     title, content, publish_date = "", "", ""
#     try:
#         art = Article(url=final_url, language="en", browser_user_agent=user_agent)
#         if html:
#             art.set_html(html)
#             art.download_state = 2
#         else:
#             art.download()
#         art.parse()
#         title = (art.title or "").strip()
#         content = _clean_text(art.text or "")
#         publish_date = _iso_utc(art.publish_date)
#         logger.debug(
#             "[Retriever-Fetch] Parse newspaper title='%s', len(content)=%d",
#             title[:50],
#             len(content),
#         )
#     except Exception as e:
#         logger.debug("[Retriever-Fetch] Parse newspaper error: %s", e, exc_info=True)

#     # 4) Readability fallback
#     if len(content) < 400 and html:
#         r_title, r_content = _readability_extract(html)
#         if r_content and len(r_content) > len(content):
#             content = r_content
#             if len(title) < 5 and r_title:
#                 title = r_title
#             logger.debug(
#                 "[Retriever-Fetch] Parse readability used (len=%d)", len(content)
#             )

#     # 5) <p> join fallback
#     if len(content) < 200 and html:
#         soup = BeautifulSoup(html, "lxml")
#         for tag in soup(
#             ["script", "style", "noscript", "iframe", "header", "footer", "form"]
#         ):
#             tag.decompose()
#         for c in soup.find_all(string=lambda s: isinstance(s, Comment)):
#             c.extract()
#         paras = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
#         joined = _clean_text("\n\n".join([t for t in paras if t]))
#         if len(joined) > len(content):
#             content = joined
#             logger.debug(
#                 "[Retriever-Fetch] Parse <p> fallback used (len=%d)", len(content)
#             )

#     # Drop empty/invalid results
#     if not title or title in ("Untitled", "MSN") or not content.strip():
#         logger.debug("[Retriever-Fetch] Dropped invalid article -> %s", final_url)
#         return None

#     title = _fix_encoding(title)
#     content = _fix_encoding(content)

#     logger.debug("[Retriever-Fetch] Completing fetch_and_parse...")
#     return {
#         "url": final_url,
#         "title": title,
#         "content": content,
#         "publish_date": publish_date,
#         "source": src or _source_from_url(final_url),
#     }

import concurrent.futures
import re
from datetime import datetime, timezone
from urllib.parse import parse_qs, urlparse
import logging

import ftfy  # pip install ftfy
import requests
from bs4 import BeautifulSoup, Comment
from dateutil import parser as dtp
from googlenewsdecoder import gnewsdecoder
from newspaper import Article
from readability import Document

# -------------------------
# Logging
# -------------------------
logging.basicConfig(level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


def _fix_encoding(s: str) -> str:
    """Fix common mojibake (weird chars like â€™ → ’)."""
    return ftfy.fix_text(s or "").strip()


def _resolve_final_url(link: str, user_agent: str, timeout: int) -> tuple[str, str]:
    """
    Return (final_url, html).
    """
    pu = urlparse(link)

    # 1) Resolve Bing redirect
    if "bing.com/news/apiclick" in link:
        qs = parse_qs(pu.query or "")
        real = qs.get("url", [None])[0]
        if real:
            logger.debug("[Retriever-Fetch] Resolve Bing redirect -> %s", real)
            return real, ""

    # 2) Resolve Google News
    is_gnews = "news.google.com" in (pu.netloc or "")
    if is_gnews:
        try:
            decoded = gnewsdecoder(link, interval=1)
            if decoded.get("status") and decoded.get("decoded_url"):
                real = decoded["decoded_url"]
                logger.debug("[Retriever-Fetch] Resolve googlenewsdecoder -> %s", real)
                return real, ""  
            else:
                logger.debug(
                    "[Retriever-Fetch] Resolve decoder failed: %s",
                    decoded.get("message"),
                )
        except Exception as e:
            logger.debug(
                "[Retriever-Fetch] Resolve decoder exception: %s", e, exc_info=True
            )

        # Fallback: ?url= param if present
        qs = parse_qs(pu.query or "")
        qurl = qs.get("url", [None])[0]
        if qurl:
            logger.debug("[Retriever-Fetch] Resolve using ?url= param: %s", qurl)
            return qurl, ""

    # 3) Not a tracked link → just return it
    return link, ""


def _iso_utc(dt) -> str:
    if not dt:
        return ""
    if isinstance(dt, datetime):
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    try:
        return dtp.parse(str(dt)).astimezone(timezone.utc).isoformat()
    except Exception:
        return ""


def _source_from_url(url: str) -> str:
    try:
        return urlparse(url).netloc or ""
    except Exception:
        return ""


def _clean_text(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"\s+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _get_headers(user_agent: str) -> dict:
    return {
        "User-Agent": user_agent,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://news.google.com/",
        "Cache-Control": "no-cache",
    }


def _amp_candidates(url: str) -> list[str]:
    """Generate a few AMP variants for stubborn publishers."""
    host = _source_from_url(url)
    cands = []
    if "nytimes.com" in host:
        if url.endswith(".html") and not url.endswith(".amp.html"):
            cands.append(url.replace(".html", ".amp.html"))
        if not url.rstrip("/").endswith("/amp"):
            cands.append(url.rstrip("/") + "/amp")
    if "washingtonpost.com" in host:
        if "outputType=amp" not in url:
            sep = "&" if "?" in url else "?"
            cands.append(url + f"{sep}outputType=amp")
        if not url.rstrip("/").endswith("/amp"):
            cands.append(url.rstrip("/") + "/amp")
    if not url.rstrip("/").endswith("/amp"):
        cands.append(url.rstrip("/") + "/amp")
    return cands


def _fetch_html(url: str, user_agent: str, timeout: int) -> tuple[str, str]:
    headers = _get_headers(user_agent)
    r = requests.get(url, headers=headers, timeout=timeout, allow_redirects=True)
    r.raise_for_status()
    return r.url, r.text or ""


def _readability_extract(html: str) -> tuple[str, str]:
    try:
        doc = Document(html)
        title = doc.short_title() or ""
        article_html = doc.summary(html_partial=True)
        soup = BeautifulSoup(article_html, "lxml")
        for tag in soup(
            ["script", "style", "noscript", "iframe", "header", "footer", "form"]
        ):
            tag.decompose()
        for c in soup.find_all(string=lambda s: isinstance(s, Comment)):
            c.extract()
        parts = []
        for p in soup.find_all(["p", "h2", "h3", "li"]):
            txt = p.get_text(" ", strip=True)
            if txt and len(txt) > 1:
                parts.append(txt)
        content = _clean_text("\n\n".join(parts))
        return title.strip(), content
    except Exception:
        return "", ""


def fetch_and_parse(url: str, user_agent: str, timeout: int = 15, debug: bool = False):
    final_url, html = _resolve_final_url(url, user_agent, timeout)
    src = _source_from_url(final_url)
    logger.debug("[Retriever-Fetch] input=%s, resolved=%s, src=%s", url, final_url, src)

    if not html:
        try:
            final_url, html = _fetch_html(final_url, user_agent, timeout)
            
            if "msn.com" in final_url:
                soup = BeautifulSoup(html, "lxml")
                canonical = soup.find("link", rel="canonical")
                og_url = soup.find("meta", {"property": "og:url"})
                real = None
                if canonical and canonical.get("href"):
                    real = canonical["href"]
                elif og_url and og_url.get("content"):
                    real = og_url["content"]

                if not real or "msn.com" in real:
                    return None
        except Exception as e:
            logger.debug("[Retriever-Fetch] Request exception: %s", e)

    if not html or len(html) < 800:
        for cand in _amp_candidates(final_url):
            try:
                u2, h2 = _fetch_html(cand, user_agent, timeout)
                if len(h2) > len(html):
                    final_url, html = u2, h2
                    break
            except Exception:
                pass

    title, content, publish_date = "", "", ""
    try:
        art = Article(url=final_url, language="en", browser_user_agent=user_agent)
        if html:
            art.set_html(html)
            art.download_state = 2
        else:
            art.download()
        art.parse()
        title = (art.title or "").strip()
        content = _clean_text(art.text or "")
        publish_date = _iso_utc(art.publish_date)
    except Exception as e:
        logger.debug("[Retriever-Fetch] Parse newspaper error: %s", e)

    if len(content) < 400 and html:
        r_title, r_content = _readability_extract(html)
        if r_content and len(r_content) > len(content):
            content = r_content
            if len(title) < 5 and r_title:
                title = r_title

    if len(content) < 200 and html:
        soup = BeautifulSoup(html, "lxml")
        for tag in soup(
            ["script", "style", "noscript", "iframe", "header", "footer", "form"]
        ):
            tag.decompose()
        for c in soup.find_all(string=lambda s: isinstance(s, Comment)):
            c.extract()
        paras = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        joined = _clean_text("\n\n".join([t for t in paras if t]))
        if len(joined) > len(content):
            content = joined

    if not title or title in ("Untitled", "MSN") or not content.strip():
        return None

    title = _fix_encoding(title)
    content = _fix_encoding(content)

    return {
        "url": final_url,
        "title": title,
        "content": content,
        "publish_date": publish_date,
        "source": src or _source_from_url(final_url),
    }

# --- NEW: Concurrent ThreadPool Wrapper ---
def fetch_and_parse_many(urls: list[str], user_agent: str, timeout: int = 15, debug: bool = False) -> list[dict]:
    """
    Concurrently fetches and parses multiple URLs using a ThreadPool.
    This bypasses network wait times without freezing FastAPI's async event loop.
    """
    results = []
    # Cap workers at 10 to avoid getting rate-limited by news publishers
    max_workers = min(10, len(urls) if urls else 1)
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks simultaneously
        future_to_url = {
            executor.submit(fetch_and_parse, url, user_agent, timeout, debug): url 
            for url in urls
        }

        # Gather results as they finish
        for future in concurrent.futures.as_completed(future_to_url):
            try:
                data = future.result()
                if data:
                    results.append(data)
            except Exception as e:
                logger.error(f"[Retriever-Fetch] Concurrency Error for {future_to_url[future]}: {e}")

    return results
