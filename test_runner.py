# test_runner.py
import asyncio
from agents import Agent, Runner
from model_config import model
from extraction import extraction_agent
import pandas as pd
import json

# ✅ Reuse your orchestrator agent setup
orchestrator_agent = Agent(
    name="Orchestrator Agent",
    instructions="""
    You are the Orchestrator Agent.
    Forward user input directly to the Extraction Agent.
    Do not summarize or modify.
    """,
    model=model,
    tools=[
        extraction_agent.as_tool(
            tool_name="extraction_tool",
            tool_description="Delegates data extraction tasks."
        )
    ]
)


# ✅ Define async test function
async def run_test_case(url: str, task: str):
    """
    Run a single test case against the ETL Agent pipeline.
    """
    user_input = f"URL: {url}\nTask: {task}"

    print(f"\n🚀 Running Test:\nURL → {url}\nTASK → {task}\n{'-'*60}")

    result = await Runner.run(starting_agent=orchestrator_agent, input=user_input)
    out = result.final_output

    print("\n=== 🧾 Result ===")
    if isinstance(out, pd.DataFrame):
        print(out.head(20).to_string(index=False))
    elif isinstance(out, list):
        for i, item in enumerate(out[:10], 1):
            print(f"{i}. {item}")
        if len(out) > 10:
            print(f"...and {len(out) - 10} more items.")
    elif isinstance(out, dict):
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print(str(out))

    # Debug executed tools
    exec_tools = getattr(result, "executed_tools", [])
    if exec_tools:
        print("\n🧩 Tools executed:", [getattr(t, "name", str(t)) for t in exec_tools])
    print("\n✅ Test completed successfully.")


# ✅ Test suite
async def main():
    """
    Define multiple test cases to verify scraping & extraction.
    """

    test_cases = [
        {
            "url": "https://books.toscrape.com/",
            "task": "Extract all product titles and prices."
        },
        {
            "url": "https://example.com/",
            "task": "Extract the main paragraph text."
        },
        {
            "url": "https://en.wikipedia.org/wiki/OpenAI",
            "task": "Extract the page title and the first paragraph."
        }
    ]

    for case in test_cases:
        await run_test_case(case["url"], case["task"])


if __name__ == "__main__":
    asyncio.run(main())
