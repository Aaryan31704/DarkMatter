import os
import re
import asyncio
from dotenv import load_dotenv

from google.genai import types
from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.runners import InMemoryRunner
from google.adk.tools import AgentTool, FunctionTool, google_search

# -------------------------------------------------------
# Load API key
# -------------------------------------------------------
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
print("GOOGLE_API_KEY is set" if GOOGLE_API_KEY else "GOOGLE_API_KEY is NOT SET")

# -------------------------------------------------------
# Helper: Clean code by stripping ```python blocks
# -------------------------------------------------------
def strip_backticks(text):
    return re.sub(r"```python|```", "", text).strip()


# -------------------------------------------------------
# A1 — CODE GENERATOR
# -------------------------------------------------------
code_writer_agent = LlmAgent(
    name="CodeWriterAgent",
    model="gemini-2.5-flash-lite",

    instruction="""
    You are a Python Code Generator.

    Your responsibilities:
    1. Understand the user's request and constraints.
    2. Strictly follow constraints such as:
       - no recursion
       - iterative only
       - avoid external libraries
       - time/memory complexity constraints
    3. Generate clean, readable, PEP8-compliant Python code.
    4. Output ONLY a code block enclosed in ```python ... ```.
    5. Do NOT add explanations or comments unless the user asks.

    Return ONLY the Python code.
    """,

    description="Generates Python code from user instructions.",
    output_key="generated_code"
)


# -------------------------------------------------------
# A2 — BUG DETECTOR (NEW)
# -------------------------------------------------------
bug_detector_agent = LlmAgent(
    name="BugDetectorAgent",
    model="gemini-2.5-flash-lite",

    instruction="""
    You are a Python Bug Detection Agent.

    Analyze the following code for:
    - logical bugs
    - runtime errors
    - uninitialized variables
    - infinite loops
    - missing edge-case handling
    - unsafe operations
    - violation of provided constraints (if any)

    Code to analyze:
    ```python
    {generated_code}
    ```

    Output MUST be in JSON with keys:
    {
      "bugs": ["list bugs here"],
      "risk_level": "Low / Medium / High"
    }

    If no bugs found, output:
    {
      "bugs": [],
      "risk_level": "Low"
    }
    """,

    description="Detects bugs and issues in generated code.",
    output_key="bug_report"
)


# -------------------------------------------------------
# A3 — REVIEWER (Now produces scoring)
# -------------------------------------------------------
code_reviewer_agent = LlmAgent(
    name="CodeReviewerAgent",
    model="gemini-2.5-flash-lite",

    instruction="""
    You are an expert Python Code Reviewer.

    Review the code and produce:
    - readability score (1–10)
    - efficiency score (1–10)
    - correctness score (1–10)
    - overall quality score (1–10)
    - concise improvement suggestions

    Code:
    ```python
    {generated_code}
    ```

    Bug Report:
    {bug_report}

    Output JSON in this format:
    {
      "readability": <int>,
      "efficiency": <int>,
      "correctness": <int>,
      "overall": <int>,
      "suggestions": ["...", "..."]
    }
    """,

    description="Reviews code and gives structured scoring.",
    output_key="review_data"
)


# -------------------------------------------------------
# A4 — CODE REFACTORER
# -------------------------------------------------------
code_refactorer_agent = LlmAgent(
    name="CodeRefactorerAgent",
    model="gemini-2.5-flash-lite",

    instruction="""
    You are a Python Code Refactoring Agent.

    Your tasks:
    1. Read the original code.
    2. Read bugs + improvement suggestions.
    3. Apply ONLY meaningful improvements:
       - fix logic bugs
       - handle edge cases
       - improve readability
       - maintain constraints
    4. If review says "no major issues" AND bug list empty → return original code unchanged.

    Original Code:
    ```python
    {generated_code}
    ```

    Bug Report:
    {bug_report}

    Review Suggestions:
    {review_data}

    Output only the FINAL PYTHON CODE in:
    ```python
    ... code ...
    ```
    """,

    description="Refactors code using review + bug report.",
    output_key="refactored_code"
)


# -------------------------------------------------------
# PIPELINE
# -------------------------------------------------------
code_pipeline_agent = SequentialAgent(
    name="DarkMatterPipeline",
    sub_agents=[
        code_writer_agent,
        bug_detector_agent,
        code_reviewer_agent,
        code_refactorer_agent
    ],
    description="Pipeline that generates → detects bugs → reviews → refactors."
)


root_agent = code_pipeline_agent
runner = InMemoryRunner(agent=root_agent)


# -------------------------------------------------------
# RUN EXAMPLE
# -------------------------------------------------------
response = asyncio.run(runner.run_debug("Write a python code to print first 10 natural numbers"))
