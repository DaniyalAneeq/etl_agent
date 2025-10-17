# extraction/agent.py
from agents import Agent
from model_config import model
from tools import fetch_html, get_basic_info

extraction_agent = Agent(
    name="HTML Extraction Agent",
    instructions="""
    You are the HTML Extraction Agent.
    You can:
    - Fetch HTML content from a given URL.
    - Retrieve basic information like page title, number of tables, and paragraphs.
    Always use the provided tools to perform these actions.
    """,
    model=model,
    tools=[fetch_html, get_basic_info]
)
