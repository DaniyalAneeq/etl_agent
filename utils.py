# utils.py
import requests
import asyncio
from typing import Optional, Literal
from playwright.async_api import async_playwright

WaitUntilType = Literal["commit", "domcontentloaded", "load", "networkidle"]


async def get_dynamic_html_async(
    url: str,
    wait_until: WaitUntilType = "networkidle",
    timeout: int = 30000
) -> str:
    """
    Async: Fetch fully rendered HTML using Playwright.
    Use this inside an async context (e.g. Agents SDK).
    """
    if not isinstance(url, str) or not url.startswith("http"):
        raise ValueError("Please provide a valid URL (starting with http or https).")

    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            page = await browser.new_page()
            await page.goto(url, wait_until=wait_until, timeout=timeout)
            html = await page.content()
            await browser.close()
            return html
    except Exception as e:
        raise RuntimeError(f"[Playwright] Failed to load {url}: {e}")


def get_html_sync(url: str, timeout: int = 15) -> str:
    """
    Pure synchronous fetch using requests.
    Does not attempt any async fallback.
    """
    if not isinstance(url, str) or not url.startswith("http"):
        raise ValueError("Please provide a valid URL (starting with http or https).")

    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        r = requests.get(url, headers=headers, timeout=timeout)
        r.raise_for_status()
        return r.text or ""
    except Exception as e:
        raise RuntimeError(f"[Requests] Failed to fetch {url}: {e}")


def get_html(url: str, allow_dynamic_fallback: bool = True) -> str:
    """
    Backwards-compatible sync wrapper:
    - Performs a synchronous requests fetch.
    - If the content looks incomplete and allow_dynamic_fallback is True:
      - If there's no running asyncio loop -> attempt to run async playwright fetch via asyncio.run
      - If there *is* a running loop (e.g. Agents SDK), do NOT attempt to run Playwright here — return the static HTML and log.
    """
    html = get_html_sync(url)
    # simple heuristics to detect JS-heavy pages
    length_ok = len(html.strip()) >= 800
    body_has_content = "<body" in html and ("<div" in html or "<p" in html or "<table" in html)
    has_large_scripts = html.count("<script") > 8

    if allow_dynamic_fallback and (not length_ok or not body_has_content or has_large_scripts):
        # If there's a currently running event loop, don't attempt to run asyncio.run here.
        try:
            loop = asyncio.get_running_loop()
            if loop.is_running():
                # Running inside an async runtime — caller should use get_dynamic_html_async().
                # Return the static HTML but include a short diagnostic message in logs.
                print("⚠ [get_html] Detected running event loop. Skipping Playwright fallback here. "
                      "If you need rendered HTML, call get_dynamic_html_async from an async context.")
                return html
        except RuntimeError:
            # No running loop — safe to run Playwright synchronously via asyncio.run
            try:
                dyn_html = asyncio.run(get_dynamic_html_async(url))
                if dyn_html and len(dyn_html.strip()) > len(html.strip()):
                    print("✅ [get_html] Playwright returned richer content; using dynamic HTML.")
                    return dyn_html
                else:
                    print("ℹ️ [get_html] Dynamic fetch completed but static HTML seems adequate.")
            except Exception as e:
                print(f"⚠ [get_html] Playwright fallback failed: {e}")

    return html


def get_head_content_type(url: str) -> Optional[str]:
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        r = requests.head(url, headers=headers, timeout=10, allow_redirects=True)
        ct = r.headers.get("Content-Type", "")
        if ct:
            return ct.lower()
    except Exception:
        pass
    try:
        r = requests.get(url, headers=headers, timeout=10)
        return r.headers.get("Content-Type", "").lower()
    except Exception:
        return None
