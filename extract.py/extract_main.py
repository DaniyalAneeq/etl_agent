# main.py
from agents import Runner, Agent
from extraction_agent import extraction_agent
from model_config import model
import asyncio
import json

# Orchestrator agent — delegates work to extraction_agent
orchestrator_agent = Agent(
    name="Orchestrator Agent",
    instructions="""
    You are the Orchestrator Agent.
    Your task is to read the user's input and decide which extraction tool to call.
    - If the user says 'get info' or 'page info', call get_basic_info.
    - If the user says 'fetch html', call fetch_html.
    Return the raw tool output, no summaries.
    """,
    model=model,
    tools=[extraction_agent.as_tool(
        tool_name="html_extraction_tool",
        tool_description="Handles fetching and analyzing HTML pages."
    )]
)

async def main():
    url = input("Enter a URL: ").strip()
    task = input("Enter task (e.g., get info or fetch html): ").strip()

    user_input = f"URL: {url}\nTask: {task}"

    result = await Runner.run(
        starting_agent=orchestrator_agent,
        input=user_input
    )

    print("\n=== RESULT ===")
    out = result.final_output
    if isinstance(out, dict):
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print(out)

if __name__ == "__main__":
    asyncio.run(main())
