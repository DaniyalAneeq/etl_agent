# extraction.py
from agents import Agent
from model_config import model
from tools import (extract_paragraph_by_title,
    fetch_csv,
    fetch_first_table,
    fetch_json,
    fetch_table_by_title,
    list_tables,
    semantic_extract_content,
)

# ======================
# --- EXTRACTION AGENT ---
# ======================

extraction_agent = Agent(
    name="Extraction Agent",
    instructions="""
    You are the Extraction Agent.
    Your job is to understand the user's natural-language instruction 
    (which may include a URL and task) and decide which extraction tool to call.

    Think about:
    - What type of content is being asked for? (table, paragraph, JSON, CSV, or semantic data)
    - Which tool fits best?
    - Which parameters (like url, title_keyword, instruction) should be passed?

    Examples:
    - "List all tables on https://example.com" → list_tables(url)
    - "Get me the table titled 'Largest banks' from https://wikipedia.org" → fetch_table_by_title(url, title_keyword="Largest banks")
    - "Extract the first table from..." → fetch_first_table(url)
    - "Fetch data from this JSON API..." → fetch_json(url)
    - "Extract all products and prices from..." → semantic_extract_content(url, instruction)
    - "Extract the paragraph titled 'History'" → extract_paragraph_by_title(url, title_keyword="History")

    Rules:
    - Always choose the most relevant tool.
    - Pass the correct arguments automatically.
    - If unsure, pick the most relevant content.
    - Return raw extracted data (DataFrame, list, or text) — no summaries.
    """,
    tools=[
        list_tables,
        fetch_table_by_title,
        fetch_first_table,
        fetch_json,
        fetch_csv,
        extract_paragraph_by_title,
        semantic_extract_content,
    ],
    model=model,
)
