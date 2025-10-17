# main.py
from agents import Agent, Runner
from model_config import model
from extraction import extraction_agent
import asyncio
import pandas as pd
import json
import sys

# Orchestrator Agent
orchestrator_agent = Agent(
    name="Orchestrator Agent",
    instructions="You are the Orchestrator Agent. Forward user requests directly to the Extraction Agent.",
    model=model,
    tools=[
        extraction_agent.as_tool(
            tool_name="extraction_tool",
            tool_description="Handles all HTML extraction and parsing tasks."
        )
    ],
)


async def run_pipeline(user_url: str, user_task: str):
    print(f"\n🚀 Running ETL pipeline...\nURL: {user_url}\nTask: {user_task}\n")

    try:
        result = await Runner.run(starting_agent=orchestrator_agent, input=f"URL: {user_url}\nTask: {user_task}")
    except Exception as e:
        print(f"❌ Pipeline error: {e}")
        return

    # Utility to get best guess at final output
    def unwrap_result(res):
        # Try typical properties in order
        for attr in ("final_output", "output_text", "output", "text"):
            val = getattr(res, attr, None)
            if val:
                return val
        # fallback to the object itself
        return res

    out = unwrap_result(result)

    print("\n=== 🧩 Extraction Result ===")
    # If it's a DataFrame
    if isinstance(out, pd.DataFrame):
        print(out.head(20).to_string(index=False))
    # If it's a pandas Series
    elif isinstance(out, (pd.Series,)):
        print(out.to_string())
    # If it's JSON-serializable dict or list
    elif isinstance(out, (dict, list)):
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        try:
            # some agents return strings
            s = str(out)
            print(s[:10000])  # cap
        except Exception:
            print(repr(out))

    # Debugging executed tools if present
    exec_tools = getattr(result, "executed_tools", None)
    if exec_tools:
        names = []
        for t in exec_tools:
            try:
                names.append(getattr(t, "name", str(t)))
            except Exception:
                names.append(str(t))
        print("\n🧠 Tools executed:", names)

    print("\n=== 🧾 Final Output Text ===")
    try:
        print(str(unwrap_result(result)))
    except Exception:
        print("(<unprintable result>)")


if __name__ == "__main__":
    # run interactively: guard against event loop already running
    if sys.version_info >= (3, 7):
        try:
            loop = asyncio.get_running_loop()
            if loop.is_running():
                # inside an environment with a running loop; cannot use asyncio.run
                # provide a synchronous fallback or instruct user
                print("⚠ There's already a running asyncio loop. Use run_pipeline from an async context.")
                # For CLI usage, we expect no running loop, so continue
        except RuntimeError:
            pass

    user_url = input("Enter the URL: ").strip()
    user_task = input("Enter your task or instruction: ").strip()
    print("\n⚙️ Running extraction...\n")
    asyncio.run(run_pipeline(user_url, user_task))
