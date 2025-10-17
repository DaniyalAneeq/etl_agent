# extraction/html_tools.py
from agents import function_tool
import requests
from bs4 import BeautifulSoup
from typing import Optional
import time

@function_tool
def fetch_html(url: str, retries: int = 3, delay: float = 2.0) -> str: # type: ignore
    """
    Fetch HTML content safely from the given URL with retries.
    Returns raw HTML text for further parsing.
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/118.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }

    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, headers=headers, timeout=15)
            response.raise_for_status()
            response.encoding = response.apparent_encoding
            return response.text
        except requests.exceptions.RequestException as e:
            if attempt < retries:
                time.sleep(delay)
            else:
                return f"❌ Failed to fetch {url}: {str(e)}"

@function_tool
def get_basic_info(url: str) -> dict:
    """
    Fetches and returns basic information about the HTML page:
    - title
    - number of tables
    - number of paragraphs
    """
    html = fetch_html(url) # type: ignore
    if not html or html.startswith("❌"):
        return {"error": html}

    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.string if soup.title else "No title found"
    num_tables = len(soup.find_all("table"))
    num_paragraphs = len(soup.find_all("p"))

    return {
        "title": title,
        "tables_found": num_tables,
        "paragraphs_found": num_paragraphs
    }
