# tools.py
from agents import function_tool, Agent, Runner
from model_config import model
import requests
from bs4 import BeautifulSoup, Tag
import pandas as pd
from io import StringIO
from typing import Optional
import re
import json
import asyncio
import inspect
from utils import get_html, get_dynamic_html_async


# ====================================
# --- TABLE EXTRACTION TOOLS ---
# ====================================

@function_tool
def list_tables(url: str, limit: int = 20) -> str:
    """List all tables on the page with index, caption, and headers."""
    html = get_html(url)
    tables = []
    try:
        tables = pd.read_html(StringIO(html), flavor="lxml")
    except Exception:
        pass

    soup = BeautifulSoup(html, "html.parser")
    bs_tables = soup.find_all("table")

    output = []
    max_tables = min(limit, max(len(tables), len(bs_tables)))

    for i in range(max_tables):
        caption_text = ""
        headers_preview = ""

        try:
            if i < len(tables):
                df = tables[i]
                headers = [str(c) for c in df.columns]
                headers_preview = ", ".join(headers[:6])
        except Exception:
            pass

        try:
            if i < len(bs_tables):
                t = bs_tables[i]
                if isinstance(t, Tag):
                    cap = t.find("caption")
                    if cap and cap.text and cap.text.strip():
                        caption_text = cap.text.strip()
                    else:
                        prev = t.find_previous(lambda tag: tag.name in ["h1", "h2", "h3", "h4", "h5", "h6"])
                        if prev and prev.text and prev.text.strip():
                            caption_text = prev.text.strip()
        except Exception:
            pass

        desc_parts = []
        if caption_text:
            desc_parts.append(f"caption -> '{caption_text}'")
        if headers_preview:
            desc_parts.append(f"headers -> {headers_preview}")
        if not desc_parts:
            desc_parts.append("no caption/headers parsed")

        output.append(f"Table {i}: " + " | ".join(desc_parts))

    if not output:
        return "⚠ No tables found on this page."

    return "\n".join(output)


@function_tool
def fetch_table_by_title(url: str, title_keyword: str) -> pd.DataFrame:
    """Find a table whose caption, headers, or nearby heading matches the keyword."""
    html = get_html(url)
    soup = BeautifulSoup(html, "html.parser")

    try:
        dfs = pd.read_html(StringIO(html), flavor="lxml")
    except Exception:
        dfs = []

    keyword = title_keyword.lower()
    bs_tables = soup.find_all("table")

    for t in bs_tables:
        if isinstance(t, Tag):
            caption = t.find("caption")
            if caption and caption.text and keyword in caption.text.strip().lower():
                return pd.read_html(StringIO(str(t)))[0]

            prev = t.find_previous(lambda tag: tag.name in ["h1", "h2", "h3", "h4", "h5", "h6"])
            if prev and prev.text and keyword in prev.text.strip().lower():
                return pd.read_html(StringIO(str(t)))[0]

    for df in dfs:
        try:
            headers = " ".join(map(str, df.columns)).lower()
            if keyword in headers:
                return df
            # fuzzy: check any cell text for keyword
            df_text = df.astype(str).apply(lambda col: col.str.lower().str.contains(keyword, na=False))
            if df_text.any(axis=None):
                return df
        except Exception:
            continue

    raise ValueError(f"⚠ No table found with keyword '{title_keyword}'.")


@function_tool
def fetch_first_table(url: str) -> pd.DataFrame:
    """Extract the first table on the page."""
    html = get_html(url)
    try:
        tables = pd.read_html(StringIO(html), flavor="lxml")
        if not tables:
            raise ValueError("⚠ No tables found on this page.")
        return tables[0]
    except Exception:
        soup = BeautifulSoup(html, "html.parser")
        t = soup.find("table")
        if not t:
            raise ValueError("⚠ No tables found on this page.")
        return pd.read_html(StringIO(str(t)))[0]


# ====================================
# --- JSON / CSV FETCHING ---
# ====================================

@function_tool
def fetch_json(url: str) -> pd.DataFrame:
    """Fetch JSON API data and return DataFrame."""
    headers = {"User-Agent": "Mozilla/5.0"}
    r = requests.get(url, headers=headers, timeout=20)
    r.raise_for_status()
    data = r.json()

    if isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, list):
                return pd.json_normalize(v)
        return pd.json_normalize(data)
    elif isinstance(data, list):
        return pd.json_normalize(data)
    else:
        raise ValueError("JSON payload could not be converted to a table.")


@function_tool
def fetch_csv(url: str) -> pd.DataFrame:
    """Fetch CSV file and return DataFrame."""
    headers = {"User-Agent": "Mozilla/5.0"}
    r = requests.get(url, headers=headers, timeout=20)
    r.raise_for_status()
    return pd.read_csv(StringIO(r.text))


# ====================================
# --- PARAGRAPH EXTRACTION ---
# ====================================

@function_tool
def extract_paragraph_by_title(url: str, title_keyword: str) -> str:
    """Extract paragraph text that appears under a heading containing title_keyword."""
    html = get_html(url)
    soup = BeautifulSoup(html, "html.parser")
    keyword = title_keyword.lower()

    for heading in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"]):
        if keyword in heading.get_text(strip=True).lower():
            content = []
            for sibling in heading.find_next_siblings():
                if sibling.name and sibling.name.startswith("h"):
                    break
                content.append(sibling.get_text(strip=True))
            return "\n".join(content).strip()

    raise ValueError(f"⚠ No paragraph found under heading '{title_keyword}'.")


# ====================================
# --- UNIVERSAL SEMANTIC EXTRACTION ---
# ====================================

@function_tool
async def semantic_extract_content(url: str, content_type: str) -> str:
    """
    Universal HTML content extractor.
    Steps:
      1) Fetch HTML (get_html will fallback to Playwright if needed).
      2) Ask a Selector Inference sub-agent for 1-3 selectors.
      3) Try those selectors on the same HTML.
      4) If nothing found, re-fetch with dynamic HTML explicitly and retry selectors.
      5) If still nothing, run heuristic extraction (class/id keywords + largest paragraphs).
    """
    # defensive: ensure args are strings
    if not isinstance(url, str) or not isinstance(content_type, str):
        raise ValueError("url and content_type must be strings")

    # 1) Fetch static (with potential automatic dynamic fallback inside get_html)
    html = get_html(url, allow_dynamic_fallback=True)
    soup = BeautifulSoup(html, "html.parser")
    content_type_clean = content_type.strip().lower()

    # Sub-agent to infer selectors
    sub_agent = Agent(
        name="Selector Inference Agent",
        instructions="""
        You are an HTML structure analyst. Given an HTML snippet and a target content type
        (e.g. 'quotes', 'products', 'articles'), return a JSON object with a "selectors" list
        containing 1-3 CSS selectors most likely to contain that content. Return ONLY JSON.
        Example:
        {"selectors": ["div.quote", "span.text"]}
        """,
        model=model,
    )

    async def _maybe_await(value):
        """If value is awaitable/coroutine, await it; otherwise return as-is."""
        try:
            if inspect.isawaitable(value):
                return await value
        except Exception:
            # if awaiting fails, fall back to str conversion
            pass
        return value

    async def parse_selector_output(result_obj):
        """
        Safely extract selector text from Runner.run() result.
        Try multiple possible attribute names and await awaitables.
        """
        candidates = []

        try:
            fo = getattr(result_obj, "final_output", None)
            if fo is not None:
                # attempt to get text attributes; they might be awaitables
                txt = getattr(fo, "text", None)
                out_txt = getattr(fo, "output_text", None) if getattr(fo, "output_text", None) else None

                # gather possibilities
                for candidate in (txt, out_txt, fo):
                    if candidate is None:
                        continue
                    candidate = await _maybe_await(candidate)
                    if isinstance(candidate, str):
                        candidates.append(candidate)

            # direct properties on result_obj
            direct = getattr(result_obj, "output_text", None) or getattr(result_obj, "output", None)
            if direct is not None:
                direct = await _maybe_await(direct)
                if isinstance(direct, str):
                    candidates.append(direct)

            # sometimes the result is a dict-like
            if isinstance(result_obj, dict):
                for k in ("final_output", "output_text", "text", "output"):
                    v = result_obj.get(k)
                    if v is None:
                        continue
                    v = await _maybe_await(v)
                    if isinstance(v, str):
                        candidates.append(v)
        except Exception:
            pass

        # sanitize candidates: coerce to string and strip
        for c in candidates:
            try:
                s = str(c).strip()
                if s:
                    return s
            except Exception:
                continue

        # last fallback
        try:
            s = str(result_obj).strip()
            return s
        except Exception:
            return ""

    # 2) Ask sub-agent for selectors
    selectors = []
    try:
        result = await Runner.run(
            starting_agent=sub_agent,
            input=f"HTML:\n{str(soup)[:8000]}\n\nTarget content type: {content_type_clean}"
        )
        selectors_text = await parse_selector_output(result)
        # attempt to parse JSON, otherwise find quoted selectors
        try:
            data = json.loads(selectors_text)
            selectors = data.get("selectors", []) if isinstance(data, dict) else []
        except Exception:
            selectors = re.findall(r'["\']([^"\']+)["\']', selectors_text or "")

        # normalize selectors
        selectors = [s.strip() for s in selectors if isinstance(s, str) and s.strip()]
    except Exception as e:
        # log and continue to fallback
        print(f"[LLM Selector inference failed] {e}")

    # 3) Try selectors on current soup
    elements = []
    if selectors:
        for sel in selectors:
            try:
                elements.extend(soup.select(sel))
            except Exception:
                pass

    # If selectors returned nothing, try dynamic fetch and re-run inference once
    if not elements:
        try:
            # NOTE: get_dynamic_html is async, await it
            dyn_html = await get_dynamic_html_async(url)
            if dyn_html and len(dyn_html.strip()) > 0:
                soup_dyn = BeautifulSoup(dyn_html, "html.parser")
                # try previously inferred selectors on dynamic soup
                for sel in selectors:
                    try:
                        elements.extend(soup_dyn.select(sel))
                    except Exception:
                        pass

                # if still empty, ask sub-agent again but now with dynamic HTML
                if not elements:
                    result2 = await Runner.run(
                        starting_agent=sub_agent,
                        input=f"HTML:\n{str(soup_dyn)[:12000]}\n\nTarget content type: {content_type_clean}"
                    )
                    selectors_text2 = await parse_selector_output(result2)
                    try:
                        data2 = json.loads(selectors_text2)
                        selectors2 = data2.get("selectors", []) if isinstance(data2, dict) else []
                    except Exception:
                        selectors2 = re.findall(r'["\']([^"\']+)["\']', selectors_text2 or "")
                    selectors2 = [s.strip() for s in selectors2 if isinstance(s, str) and s.strip()]
                    for sel in selectors2:
                        try:
                            elements.extend(soup_dyn.select(sel))
                        except Exception:
                            pass
                    # swap soup to dynamic for fallback heuristics later
                    soup = soup_dyn
        except Exception as e:
            print(f"[Dynamic fetch during selector retry failed] {e}")

    # 4) If we have elements, return cleaned text (limit length)
    if elements:
        texts = []
        for el in elements:
            try:
                t = el.get_text(" ", strip=True)
                if t:
                    texts.append(t)
            except Exception:
                pass
        # deduplicate and limit
        dedup = []
        seen = set()
        for t in texts:
            if t not in seen:
                seen.add(t)
                dedup.append(t)
        return "\n\n".join(dedup[:20])

    # 5) Heuristic fallback: class/id keyword matching and largest text blocks
    keywords = [content_type_clean, content_type_clean + "s", "item", "entry", "content", "post", "product", "price"]
    pattern = re.compile("|".join(re.escape(k) for k in keywords), re.I)

    matches = []
    for el in soup.find_all(True):
        try:
            cls = el.get("class")
            elid = el.get("id")
            if isinstance(cls, (list, tuple)):
                if any(pattern.search(str(c)) for c in cls if isinstance(c, str)):
                    matches.append(el)
                    continue
            if isinstance(elid, str) and pattern.search(elid):
                matches.append(el)
        except Exception:
            continue

    # If still empty, take largest paragraphs / text blocks
    if not matches:
        paragraphs = sorted(soup.find_all("p"), key=lambda p: len(p.get_text(strip=True)), reverse=True)
        matches = paragraphs[:10]

    # assemble text
    out_texts = []
    for el in matches[:20]:
        try:
            txt = el.get_text(" ", strip=True)
            if txt:
                out_texts.append(txt)
        except Exception:
            pass

    if out_texts:
        # dedup
        final = []
        seen = set()
        for t in out_texts:
            if t not in seen:
                seen.add(t)
                final.append(t)
        return "\n\n".join(final[:20])

    # Last resort: return a clear failure message
    return f"⚠ No content found for '{content_type}' on {url}."
