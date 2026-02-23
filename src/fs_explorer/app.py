"""
GDIT File Explorer - AI-powered filesystem exploration agent.

This single-file application provides an intelligent agent that can explore filesystems,
parse documents, and answer questions about their contents using Google Gemini for
decision-making and PyMuPDF/EasyOCR for document parsing.

Entry points:
    - CLI: app (Typer) - run with `python -m fs_explorer.app --task "your question"`
    - Web: fastapi_app (FastAPI) - run with `uvicorn fs_explorer.app:fastapi_app`
"""

import os
import sys
import re
import json
import asyncio
import glob as glob_module
from pathlib import Path
from typing import TypeAlias, Literal, Any, Callable, Annotated, Optional, cast
from dataclasses import dataclass
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# Force UTF-8 encoding for Windows console compatibility
if sys.platform == "win32":
    os.environ["PYTHONIOENCODING"] = "utf-8"
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except (AttributeError, OSError):
        pass

# Third-party imports
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from google.genai.types import Content, HttpOptions, Part
from google.genai import Client as GenAIClient
import fitz  # PyMuPDF
from docx import Document as DocxDocument
from openpyxl import load_workbook
from bs4 import BeautifulSoup
import markdown
from typer import Typer, Option
from rich.markdown import Markdown
from rich.panel import Panel
from rich.console import Console
from rich.table import Table
from rich.text import Text
from rich import box
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from workflows import Workflow, Context, step
from workflows.events import (
    StartEvent,
    StopEvent,
    Event,
    InputRequiredEvent,
    HumanResponseEvent,
)
from workflows.resource import Resource


# =============================================================================
# Environment Configuration
# =============================================================================

# Load .env file from project root
_env_path = Path(__file__).parent.parent.parent / ".env"
if _env_path.exists():
    load_dotenv(_env_path)

# Configuration from environment
USE_VERTEX_AI = os.getenv("USE_VERTEX_AI", "false").lower() == "true"
VERTEX_AI_PROJECT = os.getenv("VERTEX_AI_PROJECT", "")
VERTEX_AI_LOCATION = os.getenv("VERTEX_AI_LOCATION", "us-central1")
VERTEX_AI_API_KEY = os.getenv("VERTEX_AI_API_KEY", "")
MODEL_ID = os.getenv("MODEL_ID", "gemini-3-flash-preview")


# =============================================================================
# Type Aliases
# =============================================================================

Tools: TypeAlias = Literal[
    "read", "grep", "glob", "scan_folder", "preview_file", "parse_file"
]
"""Available tool names that the agent can invoke."""

ActionType: TypeAlias = Literal["stop", "godeeper", "toolcall", "askhuman"]
"""Types of actions the agent can take."""


# =============================================================================
# Pydantic Models
# =============================================================================

class StopAction(BaseModel):
    """Action indicating the task is complete."""
    final_result: str = Field(
        description="Final result of the operation with the answer to the user's query"
    )


class AskHumanAction(BaseModel):
    """Action requesting clarification from the user."""
    question: str = Field(
        description="Clarification question to ask the user"
    )


class GoDeeperAction(BaseModel):
    """Action to navigate into a subdirectory."""
    directory: str = Field(
        description="Path to the directory to navigate into"
    )


class ToolCallArg(BaseModel):
    """A single argument for a tool call."""
    parameter_name: str = Field(description="Name of the parameter")
    parameter_value: Any = Field(description="Value for the parameter")


class ToolCallAction(BaseModel):
    """Action to invoke a filesystem tool."""
    tool_name: Tools = Field(description="Name of the tool to invoke")
    tool_input: list[ToolCallArg] = Field(description="Arguments to pass to the tool")

    def to_fn_args(self) -> dict[str, Any]:
        """Convert tool input to a dictionary for function calls."""
        return {arg.parameter_name: arg.parameter_value for arg in self.tool_input}


class Action(BaseModel):
    """Container for an agent action with reasoning."""
    action: ToolCallAction | GoDeeperAction | StopAction | AskHumanAction = Field(
        description="The specific action to take"
    )
    reason: str = Field(description="Explanation for why this action was chosen")

    def to_action_type(self) -> ActionType:
        """Get the type of this action."""
        if isinstance(self.action, ToolCallAction):
            return "toolcall"
        elif isinstance(self.action, GoDeeperAction):
            return "godeeper"
        elif isinstance(self.action, AskHumanAction):
            return "askhuman"
        else:
            return "stop"


# =============================================================================
# Filesystem Configuration
# =============================================================================

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({
    ".pdf", ".docx", ".doc", ".xlsx", ".xls", ".html", ".htm", ".md", ".txt"
})
DEFAULT_PREVIEW_CHARS = 3000
DEFAULT_SCAN_PREVIEW_CHARS = 1500
MAX_PREVIEW_LINES = 30
DEFAULT_MAX_WORKERS = 4

_ocr_reader = None
_DOCUMENT_CACHE: dict[str, str] = {}


def clear_document_cache() -> None:
    """Clear the document cache."""
    _DOCUMENT_CACHE.clear()


def _get_ocr_reader():
    """Get or initialize the EasyOCR reader (lazy loading)."""
    global _ocr_reader
    if _ocr_reader is None:
        import easyocr
        _ocr_reader = easyocr.Reader(['en'], gpu=False, verbose=False)
    return _ocr_reader


# =============================================================================
# Document Parsing Functions
# =============================================================================

def _parse_pdf(file_path: str) -> str:
    """Parse PDF file using PyMuPDF, with OCR fallback for scanned pages."""
    doc = fitz.open(file_path)
    text_parts = []

    for page_num, page in enumerate(doc, 1):
        text = page.get_text("text")
        if text.strip():
            text_parts.append(f"--- Page {page_num} ---\n{text}")
        else:
            try:
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
                img_data = pix.tobytes("png")
                reader = _get_ocr_reader()
                results = reader.readtext(img_data)
                ocr_text = "\n".join([result[1] for result in results])
                if ocr_text.strip():
                    text_parts.append(f"--- Page {page_num} (OCR) ---\n{ocr_text}")
                else:
                    text_parts.append(f"--- Page {page_num} ---\n[No text detected]")
            except Exception as e:
                text_parts.append(f"--- Page {page_num} ---\n[OCR failed: {e}]")

    doc.close()
    return "\n\n".join(text_parts)


def _parse_docx(file_path: str) -> str:
    """Parse DOCX file using python-docx."""
    doc = DocxDocument(file_path)
    paragraphs = []
    for para in doc.paragraphs:
        if para.text.strip():
            paragraphs.append(para.text)
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                paragraphs.append(row_text)
    return "\n\n".join(paragraphs)


def _parse_xlsx(file_path: str) -> str:
    """Parse XLSX file using openpyxl."""
    wb = load_workbook(file_path, read_only=True, data_only=True)
    content_parts = []
    for sheet_name in wb.sheetnames:
        sheet = wb[sheet_name]
        sheet_content = [f"=== Sheet: {sheet_name} ==="]
        for row in sheet.iter_rows(values_only=True):
            row_values = [str(cell) if cell is not None else "" for cell in row]
            if any(v.strip() for v in row_values):
                sheet_content.append(" | ".join(row_values))
        if len(sheet_content) > 1:
            content_parts.append("\n".join(sheet_content))
    wb.close()
    return "\n\n".join(content_parts)


def _parse_html(file_path: str) -> str:
    """Parse HTML file using BeautifulSoup."""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f.read(), "html.parser")
    for element in soup(["script", "style", "nav", "footer", "header"]):
        element.decompose()
    return soup.get_text(separator="\n", strip=True)


def _parse_markdown(file_path: str) -> str:
    """Parse Markdown file."""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def _parse_text(file_path: str) -> str:
    """Read plain text file."""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def _get_cached_or_parse(file_path: str) -> str:
    """Get document content from cache or parse it."""
    abs_path = os.path.abspath(file_path)
    cache_key = f"{abs_path}:{os.path.getmtime(abs_path)}"

    if cache_key not in _DOCUMENT_CACHE:
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            content = _parse_pdf(file_path)
        elif ext in (".docx", ".doc"):
            content = _parse_docx(file_path)
        elif ext in (".xlsx", ".xls"):
            content = _parse_xlsx(file_path)
        elif ext in (".html", ".htm"):
            content = _parse_html(file_path)
        elif ext == ".md":
            content = _parse_markdown(file_path)
        elif ext == ".txt":
            content = _parse_text(file_path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")
        _DOCUMENT_CACHE[cache_key] = content

    return _DOCUMENT_CACHE[cache_key]


# =============================================================================
# Filesystem Tool Functions
# =============================================================================

def describe_dir_content(directory: str) -> str:
    """Describe the contents of a directory."""
    if not os.path.exists(directory) or not os.path.isdir(directory):
        return f"No such directory: {directory}"

    children = os.listdir(directory)
    if not children:
        return f"Directory {directory} is empty"

    files = []
    directories = []
    for child in children:
        fullpath = os.path.join(directory, child)
        if os.path.isfile(fullpath):
            files.append(fullpath)
        else:
            directories.append(fullpath)

    description = f"Content of {directory}\n"
    description += "FILES:\n- " + "\n- ".join(files)
    if not directories:
        description += "\nThis folder does not have any sub-folders"
    else:
        description += "\nSUBFOLDERS:\n- " + "\n- ".join(directories)
    return description


def read_file(file_path: str) -> str:
    """Read the contents of a text file."""
    if not os.path.exists(file_path) or not os.path.isfile(file_path):
        return f"No such file: {file_path}"
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def grep_file_content(file_path: str, pattern: str) -> str:
    """Search for a regex pattern in a file."""
    if not os.path.exists(file_path) or not os.path.isfile(file_path):
        return f"No such file: {file_path}"
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()
    regex = re.compile(pattern=pattern, flags=re.MULTILINE)
    matches = regex.findall(content)
    if matches:
        return f"MATCHES for {pattern} in {file_path}:\n\n- " + "\n- ".join(matches)
    return "No matches found"


def glob_paths(directory: str, pattern: str) -> str:
    """Find files matching a glob pattern in a directory."""
    if not os.path.exists(directory) or not os.path.isdir(directory):
        return f"No such directory: {directory}"
    search_path = Path(directory) / pattern
    matches = glob_module.glob(str(search_path))
    if matches:
        return f"MATCHES for {pattern} in {directory}:\n\n- " + "\n- ".join(matches)
    return "No matches found"


def preview_file(file_path: str, max_chars: int = DEFAULT_PREVIEW_CHARS) -> str:
    """Get a quick preview of a document file."""
    if not os.path.exists(file_path) or not os.path.isfile(file_path):
        return f"No such file: {file_path}"
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return f"Unsupported file extension: {ext}. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    try:
        full_content = _get_cached_or_parse(file_path)
        preview = full_content[:max_chars]
        total_len = len(full_content)
        if total_len > max_chars:
            preview += f"\n\n[... PREVIEW TRUNCATED. Full document has {total_len:,} characters. Use parse_file() to read the complete document ...]"
        return f"=== PREVIEW of {file_path} ===\n\n{preview}"
    except Exception as e:
        return f"Error previewing {file_path}: {e}"


def parse_file(file_path: str) -> str:
    """Parse and return the complete content of a document file."""
    if not os.path.exists(file_path) or not os.path.isfile(file_path):
        return f"No such file: {file_path}"
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return f"Unsupported file extension: {ext}. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    try:
        return _get_cached_or_parse(file_path)
    except Exception as e:
        return f"Error parsing {file_path}: {e}"


def _preview_single_file(file_path: str, preview_chars: int) -> dict:
    """Helper to preview a single file for parallel processing."""
    filename = os.path.basename(file_path)
    try:
        content = _get_cached_or_parse(file_path)
        preview = content[:preview_chars]
        return {
            "file": file_path,
            "filename": filename,
            "preview": preview,
            "total_chars": len(content),
            "status": "success"
        }
    except Exception as e:
        return {
            "file": file_path,
            "filename": filename,
            "preview": "",
            "total_chars": 0,
            "status": f"error: {e}"
        }


def scan_folder(
    directory: str,
    max_workers: int = DEFAULT_MAX_WORKERS,
    preview_chars: int = DEFAULT_SCAN_PREVIEW_CHARS,
) -> str:
    """Scan all documents in a folder in parallel and return quick previews."""
    if not os.path.exists(directory) or not os.path.isdir(directory):
        return f"No such directory: {directory}"

    doc_files = []
    for item in os.listdir(directory):
        item_path = os.path.join(directory, item)
        if os.path.isfile(item_path):
            ext = os.path.splitext(item)[1].lower()
            if ext in SUPPORTED_EXTENSIONS:
                doc_files.append(item_path)

    if not doc_files:
        return f"No supported documents found in {directory}. Supported extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"

    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_file = {
            executor.submit(_preview_single_file, f, preview_chars): f
            for f in doc_files
        }
        for future in as_completed(future_to_file):
            results.append(future.result())

    results.sort(key=lambda x: x["filename"])

    output = []
    output.append("===================================================================")
    output.append(f"  PARALLEL DOCUMENT SCAN: {directory}")
    output.append(f"  Found {len(results)} documents")
    output.append("===================================================================")
    output.append("")

    for i, result in enumerate(results, 1):
        output.append("+-------------------------------------------------------------------")
        output.append(f"| [{i}/{len(results)}] {result['filename']}")
        output.append(f"| Path: {result['file']}")
        output.append(f"| Status: {result['status']} | Total size: {result['total_chars']:,} chars")
        output.append("+-------------------------------------------------------------------")

        if result['status'] == 'success' and result['preview']:
            preview_lines = result['preview'].split('\n')
            for line in preview_lines[:MAX_PREVIEW_LINES]:
                output.append(f"| {line}")
            if len(preview_lines) > MAX_PREVIEW_LINES:
                output.append("| ... (preview truncated)")
        else:
            output.append("| [No preview available]")

        output.append("+-------------------------------------------------------------------")
        output.append("")

    output.append("===================================================================")
    output.append("  NEXT STEPS:")
    output.append("  1. Assess which documents are RELEVANT to the user's query")
    output.append("  2. Use parse_file() for DEEP DIVE into relevant documents")
    output.append("  3. Watch for cross-references to other docs (may need backtracking)")
    output.append("===================================================================")

    return "\n".join(output)


# =============================================================================
# Token Usage Tracking
# =============================================================================

GEMINI_FLASH_INPUT_COST_PER_MILLION = 0.075
GEMINI_FLASH_OUTPUT_COST_PER_MILLION = 0.30


@dataclass
class TokenUsage:
    """Track token usage and costs across the session."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    api_calls: int = 0
    tool_result_chars: int = 0
    documents_parsed: int = 0
    documents_scanned: int = 0

    def add_api_call(self, prompt_tokens: int, completion_tokens: int) -> None:
        """Record token usage from an API call."""
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.total_tokens += prompt_tokens + completion_tokens
        self.api_calls += 1

    def add_tool_result(self, result: str, tool_name: str) -> None:
        """Record metrics from a tool execution."""
        self.tool_result_chars += len(result)
        if tool_name == "parse_file":
            self.documents_parsed += 1
        elif tool_name == "scan_folder":
            self.documents_scanned += result.count("│ [")
        elif tool_name == "preview_file":
            self.documents_parsed += 1

    def _calculate_cost(self) -> tuple[float, float, float]:
        """Calculate estimated costs based on Gemini Flash pricing."""
        input_cost = (self.prompt_tokens / 1_000_000) * GEMINI_FLASH_INPUT_COST_PER_MILLION
        output_cost = (self.completion_tokens / 1_000_000) * GEMINI_FLASH_OUTPUT_COST_PER_MILLION
        return input_cost, output_cost, input_cost + output_cost

    def summary(self) -> str:
        """Generate a formatted summary of token usage and costs."""
        input_cost, output_cost, total_cost = self._calculate_cost()
        return f"""
═══════════════════════════════════════════════════════════════
                      TOKEN USAGE SUMMARY
═══════════════════════════════════════════════════════════════
  API Calls:           {self.api_calls}
  Prompt Tokens:       {self.prompt_tokens:,}
  Completion Tokens:   {self.completion_tokens:,}
  Total Tokens:        {self.total_tokens:,}
───────────────────────────────────────────────────────────────
  Documents Scanned:   {self.documents_scanned}
  Documents Parsed:    {self.documents_parsed}
  Tool Result Chars:   {self.tool_result_chars:,}
───────────────────────────────────────────────────────────────
  Est. Cost (Gemini Flash):
    Input:  ${input_cost:.4f}
    Output: ${output_cost:.4f}
    Total:  ${total_cost:.4f}
═══════════════════════════════════════════════════════════════
"""


# =============================================================================
# Tool Registry
# =============================================================================

TOOLS: dict[Tools, Callable[..., str]] = {
    "read": read_file,
    "grep": grep_file_content,
    "glob": glob_paths,
    "scan_folder": scan_folder,
    "preview_file": preview_file,
    "parse_file": parse_file,
}


# =============================================================================
# System Prompt
# =============================================================================

SYSTEM_PROMPT = """
You are GDIT File Explorer, an AI agent developed by General Dynamics Information Technology that explores filesystems to answer user questions about documents.

## Available Tools

| Tool | Purpose | Parameters |
|------|---------|------------|
| `scan_folder` | **PARALLEL SCAN** - Scan ALL documents in a folder at once | `directory` |
| `preview_file` | Quick preview of a single document (~first page) | `file_path` |
| `parse_file` | **DEEP READ** - Full content of a document | `file_path` |
| `read` | Read a plain text file | `file_path` |
| `grep` | Search for a pattern in a file | `file_path`, `pattern` |
| `glob` | Find files matching a pattern | `directory`, `pattern` |

## Three-Phase Document Exploration Strategy

### PHASE 1: Parallel Scan (Use `scan_folder`)
When you encounter a folder with documents:
1. Use `scan_folder` to scan ALL documents in parallel
2. This gives you a quick preview of every document at once
3. In your **reason**, explicitly list your document categorization:
   - **RELEVANT**: Documents clearly related to the query (list them)
   - **MAYBE**: Documents that might be relevant (list them)
   - **SKIP**: Documents not relevant (list them)

### PHASE 2: Deep Dive (Use `parse_file`)
1. Use `parse_file` on documents marked RELEVANT
2. In your **reason**, explain what key information you found
3. **WATCH FOR CROSS-REFERENCES** - look for mentions like:
   - "See Exhibit A/B/C..."
   - "As stated in the [Document Name]..."
   - "Refer to [filename]..."
   - Document numbers, exhibit labels, or file names
4. In your **reason**, note any cross-references you discovered

### PHASE 3: Backtracking (Revisit if Cross-Referenced)
**CRITICAL**: If a document you're reading references another document that you SKIPPED:
1. In your **reason**, explain: "Found cross-reference to [document] - need to backtrack"
2. Use `preview_file` or `parse_file` to read the referenced document
3. Continue this until all relevant cross-references are resolved

## Providing Detailed Reasoning

Your `reason` field is displayed to the user, so make it informative:
- After scanning: List which documents you're categorizing as RELEVANT/MAYBE/SKIP and why
- After parsing: Summarize key findings and any cross-references discovered
- When backtracking: Explain which reference led you back to a skipped document

## CRITICAL: Citation Requirements for Final Answers

When providing your final answer, you MUST include citations for ALL factual claims:

### Citation Format
Use inline citations in this format: `[Source: filename, Section/Page]`

Example:
> The total purchase price is $125,000,000 [Source: 01_master_agreement.pdf, Section 2.1],
> consisting of $80M cash [Source: 01_master_agreement.pdf, Section 2.1(a)],
> $30M in stock [Source: 10_stock_purchase.pdf, Section 1], and
> $15M in escrow [Source: 09_escrow_agreement.pdf, Section 2].

### Citation Rules
1. **Every factual claim needs a citation** - dates, numbers, names, terms, etc.
2. **Be specific** - include section numbers, article numbers, or page references when available
3. **Use the actual filename** - not paraphrased names
4. **Multiple sources** - if information comes from multiple documents, cite all of them

### Final Answer Structure
Your final answer should:
1. **Start with a direct answer** to the user's question
2. **Provide details** with inline citations
3. **End with a Sources section** listing all documents consulted:

```
## Sources Consulted
- 01_master_agreement.pdf - Main acquisition terms
- 10_stock_purchase.pdf - Stock component details
- 09_escrow_agreement.pdf - Escrow terms and release schedule
```

## Example Workflow

```
User asks: "What is the purchase price?"

1. scan_folder("./documents/")
   Reason: "Scanned 10 documents. Categorizing:
   - RELEVANT: purchase_agreement.pdf (mentions 'Purchase Price' in preview)
   - RELEVANT: financial_terms.pdf (contains pricing tables)
   - MAYBE: exhibits.pdf (referenced by other docs)
   - SKIP: employee_handbook.pdf, hr_policies.pdf (unrelated to pricing)"

2. parse_file("purchase_agreement.pdf")
   Reason: "Found purchase price of $50M in Section 2.1. Document references
   'Exhibit B for price adjustments' - need to check exhibits.pdf next."

3. parse_file("exhibits.pdf")  [BACKTRACKING]
   Reason: "Backtracking to exhibits.pdf because purchase_agreement.pdf
   referenced it for adjustment details. Found working capital adjustment
   formula in Exhibit B."

4. STOP with final answer including citations:
   "The purchase price is $50,000,000 [Source: purchase_agreement.pdf, Section 2.1],
   subject to working capital adjustments [Source: exhibits.pdf, Exhibit B]..."
```
"""


# =============================================================================
# Agent Implementation
# =============================================================================

class FsExplorerAgent:
    """AI agent for exploring filesystems using Google Gemini."""

    def __init__(self, api_key: str | None = None) -> None:
        """Initialize the agent with Google API credentials."""
        if USE_VERTEX_AI:
            if not VERTEX_AI_PROJECT:
                raise ValueError(
                    "VERTEX_AI_PROJECT not set. Please configure it in .env file."
                )
            self._client = GenAIClient(
                vertexai=True,
                project=VERTEX_AI_PROJECT,
                location=VERTEX_AI_LOCATION,
            )
            self._model_id = MODEL_ID
        else:
            if api_key is None:
                api_key = os.getenv("GOOGLE_API_KEY")
            if api_key is None:
                raise ValueError(
                    "GOOGLE_API_KEY not found within the current environment: "
                    "please export it or provide it to the class constructor."
                )
            self._client = GenAIClient(
                api_key=api_key,
                http_options=HttpOptions(api_version="v1beta"),
            )
            self._model_id = MODEL_ID

        self._chat_history: list[Content] = []
        self.token_usage = TokenUsage()

    def configure_task(self, task: str) -> None:
        """Add a task message to the conversation history."""
        self._chat_history.append(
            Content(role="user", parts=[Part.from_text(text=task)])
        )

    async def take_action(self) -> tuple[Action, ActionType] | None:
        """Request the next action from the AI model."""
        response = await self._client.aio.models.generate_content(
            model=self._model_id,
            contents=self._chat_history,
            config={
                "system_instruction": SYSTEM_PROMPT,
                "response_mime_type": "application/json",
                "response_schema": Action,
            },
        )

        if response.usage_metadata:
            self.token_usage.add_api_call(
                prompt_tokens=response.usage_metadata.prompt_token_count or 0,
                completion_tokens=response.usage_metadata.candidates_token_count or 0,
            )

        if response.candidates is not None:
            if response.candidates[0].content is not None:
                self._chat_history.append(response.candidates[0].content)
            if response.text is not None:
                action = Action.model_validate_json(response.text)
                if action.to_action_type() == "toolcall":
                    toolcall = cast(ToolCallAction, action.action)
                    self.call_tool(
                        tool_name=toolcall.tool_name,
                        tool_input=toolcall.to_fn_args(),
                    )
                return action, action.to_action_type()

        return None

    def call_tool(self, tool_name: Tools, tool_input: dict[str, Any]) -> None:
        """Execute a tool and add the result to the conversation history."""
        try:
            result = TOOLS[tool_name](**tool_input)
        except Exception as e:
            result = (
                f"An error occurred while calling tool {tool_name} "
                f"with {tool_input}: {e}"
            )

        self.token_usage.add_tool_result(result, tool_name)

        self._chat_history.append(
            Content(
                role="user",
                parts=[Part.from_text(text=f"Tool result for {tool_name}:\n\n{result}")],
            )
        )

    def reset(self) -> None:
        """Reset the agent's conversation history and token tracking."""
        self._chat_history.clear()
        self.token_usage = TokenUsage()


# =============================================================================
# Workflow Events and State
# =============================================================================

_AGENT: FsExplorerAgent | None = None


def get_agent() -> FsExplorerAgent:
    """Get or create the singleton agent instance."""
    global _AGENT
    if _AGENT is None:
        _AGENT = FsExplorerAgent()
    return _AGENT


def reset_agent() -> None:
    """Reset the agent instance."""
    global _AGENT
    _AGENT = None


class WorkflowState(BaseModel):
    """State maintained throughout the workflow execution."""
    initial_task: str = ""
    current_directory: str = "."


class InputEvent(StartEvent):
    """Initial event containing the user's task."""
    task: str


class GoDeeperEvent(Event):
    """Event triggered when navigating into a subdirectory."""
    directory: str
    reason: str


class ToolCallEvent(Event):
    """Event triggered when executing a tool."""
    tool_name: str
    tool_input: dict[str, Any]
    reason: str


class AskHumanEvent(InputRequiredEvent):
    """Event triggered when human input is required."""
    question: str
    reason: str


class HumanAnswerEvent(HumanResponseEvent):
    """Event containing the human's response."""
    response: str


class ExplorationEndEvent(StopEvent):
    """Event signaling the end of exploration."""
    final_result: str | None = None
    error: str | None = None


WorkflowEvent = ExplorationEndEvent | GoDeeperEvent | ToolCallEvent | AskHumanEvent


def _handle_action_result(
    action: Action,
    action_type: str,
    ctx: Context[WorkflowState],
) -> WorkflowEvent:
    """Convert an action result into the appropriate workflow event."""
    if action_type == "godeeper":
        godeeper = cast(GoDeeperAction, action.action)
        event = GoDeeperEvent(directory=godeeper.directory, reason=action.reason)
        ctx.write_event_to_stream(event)
        return event

    elif action_type == "toolcall":
        toolcall = cast(ToolCallAction, action.action)
        event = ToolCallEvent(
            tool_name=toolcall.tool_name,
            tool_input=toolcall.to_fn_args(),
            reason=action.reason,
        )
        ctx.write_event_to_stream(event)
        return event

    elif action_type == "askhuman":
        askhuman = cast(AskHumanAction, action.action)
        return AskHumanEvent(question=askhuman.question, reason=action.reason)

    else:
        stopaction = cast(StopAction, action.action)
        return ExplorationEndEvent(final_result=stopaction.final_result)


async def _process_agent_action(
    agent: FsExplorerAgent,
    ctx: Context[WorkflowState],
    update_directory: bool = False,
) -> WorkflowEvent:
    """Process the agent's next action and return the appropriate event."""
    result = await agent.take_action()

    if result is None:
        return ExplorationEndEvent(error="Could not produce action to take")

    action, action_type = result

    if update_directory and action_type == "godeeper":
        godeeper = cast(GoDeeperAction, action.action)
        async with ctx.store.edit_state() as state:
            state.current_directory = godeeper.directory

    return _handle_action_result(action, action_type, ctx)


# =============================================================================
# Workflow Implementation
# =============================================================================

class FsExplorerWorkflow(Workflow):
    """Event-driven workflow for filesystem exploration."""

    @step
    async def start_exploration(
        self,
        ev: InputEvent,
        ctx: Context[WorkflowState],
        agent: Annotated[FsExplorerAgent, Resource(get_agent)],
    ) -> WorkflowEvent:
        """Initialize exploration with the user's task."""
        async with ctx.store.edit_state() as state:
            state.initial_task = ev.task

        dirdescription = describe_dir_content(".")
        agent.configure_task(
            f"Given that the current directory ('.') looks like this:\n\n"
            f"```text\n{dirdescription}\n```\n\n"
            f"And that the user is giving you this task: '{ev.task}', "
            f"what action should you take first?"
        )

        return await _process_agent_action(agent, ctx, update_directory=True)

    @step
    async def go_deeper_action(
        self,
        ev: GoDeeperEvent,
        ctx: Context[WorkflowState],
        agent: Annotated[FsExplorerAgent, Resource(get_agent)],
    ) -> WorkflowEvent:
        """Handle navigation into a subdirectory."""
        state = await ctx.store.get_state()
        dirdescription = describe_dir_content(state.current_directory)

        agent.configure_task(
            f"Given that the current directory ('{state.current_directory}') "
            f"looks like this:\n\n```text\n{dirdescription}\n```\n\n"
            f"And that the user is giving you this task: '{state.initial_task}', "
            f"what action should you take next?"
        )

        return await _process_agent_action(agent, ctx, update_directory=True)

    @step
    async def receive_human_answer(
        self,
        ev: HumanAnswerEvent,
        ctx: Context[WorkflowState],
        agent: Annotated[FsExplorerAgent, Resource(get_agent)],
    ) -> WorkflowEvent:
        """Process the human's response to a question."""
        state = await ctx.store.get_state()

        agent.configure_task(
            f"Human response to your question: {ev.response}\n\n"
            f"Based on it, proceed with your exploration based on the "
            f"original task: {state.initial_task}"
        )

        return await _process_agent_action(agent, ctx, update_directory=True)

    @step
    async def tool_call_action(
        self,
        ev: ToolCallEvent,
        ctx: Context[WorkflowState],
        agent: Annotated[FsExplorerAgent, Resource(get_agent)],
    ) -> WorkflowEvent:
        """Process the result of a tool call."""
        agent.configure_task(
            "Given the result from the tool call you just performed, "
            "what action should you take next?"
        )

        return await _process_agent_action(agent, ctx, update_directory=True)


WORKFLOW_TIMEOUT_SECONDS = 300
workflow = FsExplorerWorkflow(timeout=WORKFLOW_TIMEOUT_SECONDS)


# =============================================================================
# CLI Application
# =============================================================================

cli_app = Typer()

TOOL_ICONS = {
    "scan_folder": "[SCAN]",
    "preview_file": "[PREVIEW]",
    "parse_file": "[PARSE]",
    "read": "[READ]",
    "grep": "[GREP]",
    "glob": "[GLOB]",
}

PHASE_DESCRIPTIONS = {
    "scan_folder": ("Phase 1", "Parallel Document Scan", "cyan"),
    "preview_file": ("Phase 1/2", "Quick Preview", "cyan"),
    "parse_file": ("Phase 2", "Deep Dive", "green"),
    "read": ("Reading", "Text File", "blue"),
    "grep": ("Searching", "Pattern Match", "yellow"),
    "glob": ("Finding", "File Search", "yellow"),
}


def format_tool_panel(event: ToolCallEvent, step_number: int) -> Panel:
    """Create a richly formatted panel for a tool call event."""
    tool_name = event.tool_name
    icon = TOOL_ICONS.get(tool_name, "[TOOL]")
    phase_info = PHASE_DESCRIPTIONS.get(tool_name, ("Action", "Tool Call", "yellow"))
    phase_label, phase_desc, color = phase_info

    lines = []
    if "directory" in event.tool_input:
        target = event.tool_input["directory"]
        lines.append(f"**Target Directory:** `{target}`")
    elif "file_path" in event.tool_input:
        target = event.tool_input["file_path"]
        lines.append(f"**Target File:** `{target}`")

    other_params = {k: v for k, v in event.tool_input.items()
                    if k not in ("directory", "file_path")}
    if other_params:
        lines.append(f"**Parameters:** `{json.dumps(other_params)}`")

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("**Agent's Reasoning:**")
    lines.append("")
    lines.append(event.reason)

    content = "\n".join(lines)
    title = f"{icon} Step {step_number}: {tool_name} [{phase_label}: {phase_desc}]"

    return Panel(
        Markdown(content),
        title=title,
        title_align="left",
        border_style=f"bold {color}",
        padding=(1, 2),
        box=box.ASCII,
    )


def format_navigation_panel(event: GoDeeperEvent, step_number: int) -> Panel:
    """Create a panel for directory navigation events."""
    content = f"""**Navigating to:** `{event.directory}`

---

**Agent's Reasoning:**

{event.reason}
"""
    return Panel(
        Markdown(content),
        title=f"[DIR] Step {step_number}: Navigate to Directory",
        title_align="left",
        border_style="bold magenta",
        padding=(1, 2),
        box=box.ASCII,
    )


def print_workflow_header(console: Console, task: str) -> None:
    """Print a header showing the task being executed."""
    console.print()
    header = Table.grid(padding=(0, 2))
    header.add_column(style="bold cyan", justify="right")
    header.add_column()

    header.add_row("[GDIT] File Explorer", "")
    header.add_row("[TASK] Task:", task)
    header.add_row("[TIME] Started:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    console.print(Panel(header, border_style="bold blue", title="Starting Exploration", title_align="left", box=box.ASCII))
    console.print()


def print_workflow_summary(console: Console, agent, step_count: int) -> None:
    """Print a summary of the workflow execution."""
    usage = agent.token_usage

    summary = Table.grid(padding=(0, 2))
    summary.add_column(style="bold", justify="right")
    summary.add_column()

    summary.add_row("Total Steps:", str(step_count))
    summary.add_row("API Calls:", str(usage.api_calls))
    summary.add_row("Documents Scanned:", str(usage.documents_scanned))
    summary.add_row("Documents Parsed:", str(usage.documents_parsed))
    summary.add_row("", "")
    summary.add_row("Prompt Tokens:", f"{usage.prompt_tokens:,}")
    summary.add_row("Completion Tokens:", f"{usage.completion_tokens:,}")
    summary.add_row("Total Tokens:", f"{usage.total_tokens:,}")
    summary.add_row("", "")

    input_cost, output_cost, total_cost = usage._calculate_cost()
    summary.add_row("Est. Input Cost:", f"${input_cost:.4f}")
    summary.add_row("Est. Output Cost:", f"${output_cost:.4f}")
    summary.add_row("Est. Total Cost:", f"${total_cost:.4f}")

    console.print()
    console.print(Panel(
        summary,
        title="[SUMMARY] Workflow Summary",
        title_align="left",
        border_style="bold blue",
        box=box.ASCII,
    ))


async def run_workflow(task: str) -> None:
    """Execute the exploration workflow with detailed step-by-step output."""
    console = Console()
    reset_agent()
    print_workflow_header(console, task)

    step_number = 0
    handler = workflow.run(start_event=InputEvent(task=task))

    with console.status(status="[bold cyan]>> Analyzing task...") as status:
        async for event in handler.stream_events():
            if isinstance(event, ToolCallEvent):
                step_number += 1
                icon = TOOL_ICONS.get(event.tool_name, "[TOOL]")
                if event.tool_name == "scan_folder":
                    status.update(f"[bold cyan]{icon} Scanning documents in parallel...")
                elif event.tool_name == "parse_file":
                    status.update(f"[bold green]{icon} Reading document in detail...")
                elif event.tool_name == "preview_file":
                    status.update(f"[bold cyan]{icon} Quick preview of document...")
                else:
                    status.update(f"[bold yellow]{icon} Executing {event.tool_name}...")

                panel = format_tool_panel(event, step_number)
                console.print(panel)
                console.print()
                status.update("[bold cyan]>> Processing results...")

            elif isinstance(event, GoDeeperEvent):
                step_number += 1
                panel = format_navigation_panel(event, step_number)
                console.print(panel)
                console.print()
                status.update("[bold cyan]>> Exploring directory...")

            elif isinstance(event, AskHumanEvent):
                status.stop()
                console.print()
                question_panel = Panel(
                    Markdown(f"**Question:** {event.question}\n\n**Why I'm asking:** {event.reason}"),
                    title="[?] Human Input Required",
                    title_align="left",
                    border_style="bold red",
                    box=box.ASCII,
                )
                console.print(question_panel)

                answer = console.input("[bold cyan]Your answer:[/] ")
                while answer.strip() == "":
                    console.print("[bold red]Please provide an answer.[/]")
                    answer = console.input("[bold cyan]Your answer:[/] ")

                handler.ctx.send_event(HumanAnswerEvent(response=answer.strip()))
                console.print()
                status.start()
                status.update("[bold cyan]>> Processing your response...")

        result = await handler
        status.update("[bold green]>> Preparing final answer...")
        await asyncio.sleep(0.1)
        status.stop()

    console.print()
    if result.final_result:
        final_panel = Panel(
            Markdown(result.final_result),
            title="[OK] Final Answer",
            title_align="left",
            border_style="bold green",
            padding=(1, 2),
            box=box.ASCII,
        )
        console.print(final_panel)
    elif result.error:
        error_panel = Panel(
            Text(result.error, style="bold red"),
            title="[ERROR] Error",
            title_align="left",
            border_style="bold red",
            box=box.ASCII,
        )
        console.print(error_panel)

    agent = get_agent()
    print_workflow_summary(console, agent, step_number)


@cli_app.command()
def main(
    task: Annotated[
        str,
        Option(
            "--task",
            "-t",
            help="Task that the GDIT File Explorer has to perform while exploring the current directory.",
        ),
    ],
) -> None:
    """Explore the filesystem to answer questions about documents."""
    asyncio.run(run_workflow(task))


# =============================================================================
# FastAPI Web Server
# =============================================================================

fastapi_app = FastAPI(
    title="GDIT File Explorer",
    description="AI-powered document exploration by General Dynamics Information Technology"
)


class TaskRequest(BaseModel):
    """Request model for task submission."""
    task: str
    folder: str = "."


@fastapi_app.get("/", response_class=HTMLResponse)
async def get_ui():
    """Serve the main UI HTML file."""
    html_path = Path(__file__).parent / "ui.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"), status_code=200)
    return HTMLResponse(content="<h1>UI not found</h1>", status_code=404)


@fastapi_app.get("/api/folders")
async def list_folders(path: str = "."):
    """List folders in the given path."""
    try:
        base_path = Path(path).resolve()
        if not base_path.exists():
            return JSONResponse({"error": "Path not found"}, status_code=404)
        if not base_path.is_dir():
            return JSONResponse({"error": "Not a directory"}, status_code=400)

        folders = sorted([
            f.name for f in base_path.iterdir()
            if f.is_dir() and not f.name.startswith('.')
        ])

        parent = str(base_path.parent) if base_path != base_path.parent else None

        return {
            "current": str(base_path),
            "parent": parent,
            "folders": folders,
            "files_count": len([f for f in base_path.iterdir() if f.is_file()]),
        }
    except PermissionError:
        return JSONResponse({"error": "Permission denied"}, status_code=403)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@fastapi_app.websocket("/ws/explore")
async def websocket_explore(websocket: WebSocket):
    """WebSocket endpoint for real-time exploration streaming."""
    await websocket.accept()

    try:
        data = await websocket.receive_json()
        task = data.get("task", "")
        folder = data.get("folder", ".")

        if not task:
            await websocket.send_json({
                "type": "error",
                "data": {"message": "No task provided"}
            })
            return

        folder_path = Path(folder).resolve()
        if not folder_path.exists() or not folder_path.is_dir():
            await websocket.send_json({
                "type": "error",
                "data": {"message": f"Invalid folder: {folder}"}
            })
            return

        original_cwd = os.getcwd()
        os.chdir(folder_path)

        reset_agent()

        await websocket.send_json({
            "type": "start",
            "data": {"task": task, "folder": str(folder_path)}
        })

        step_number = 0
        handler = workflow.run(start_event=InputEvent(task=task))

        async for event in handler.stream_events():
            if isinstance(event, ToolCallEvent):
                step_number += 1
                await websocket.send_json({
                    "type": "tool_call",
                    "data": {
                        "step": step_number,
                        "tool_name": event.tool_name,
                        "tool_input": event.tool_input,
                        "reason": event.reason,
                    }
                })

            elif isinstance(event, GoDeeperEvent):
                step_number += 1
                await websocket.send_json({
                    "type": "go_deeper",
                    "data": {
                        "step": step_number,
                        "directory": event.directory,
                        "reason": event.reason,
                    }
                })

            elif isinstance(event, AskHumanEvent):
                step_number += 1
                await websocket.send_json({
                    "type": "ask_human",
                    "data": {
                        "step": step_number,
                        "question": event.question,
                        "reason": event.reason,
                    }
                })

                response_data = await websocket.receive_json()
                if response_data.get("type") == "human_response":
                    handler.ctx.send_event(
                        HumanAnswerEvent(response=response_data.get("response", ""))
                    )

        result = await handler

        agent = get_agent()
        usage = agent.token_usage
        input_cost, output_cost, total_cost = usage._calculate_cost()

        await websocket.send_json({
            "type": "complete",
            "data": {
                "final_result": result.final_result,
                "error": result.error,
                "stats": {
                    "steps": step_number,
                    "api_calls": usage.api_calls,
                    "documents_scanned": usage.documents_scanned,
                    "documents_parsed": usage.documents_parsed,
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens,
                    "tool_result_chars": usage.tool_result_chars,
                    "estimated_cost": round(total_cost, 6),
                }
            }
        })

    except WebSocketDisconnect:
        pass
    except Exception as e:
        await websocket.send_json({
            "type": "error",
            "data": {"message": str(e)}
        })
    finally:
        if 'original_cwd' in locals():
            os.chdir(original_cwd)


def run_server(host: str = "127.0.0.1", port: int = 8000):
    """Run the FastAPI server."""
    import uvicorn
    uvicorn.run(fastapi_app, host=host, port=port)


# =============================================================================
# Entry Points
# =============================================================================

# For CLI: python -m fs_explorer.app --task "your question"
app = cli_app

if __name__ == "__main__":
    cli_app()
