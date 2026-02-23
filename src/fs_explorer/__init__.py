"""
FsExplorer - AI-powered filesystem exploration agent.

This package provides an intelligent agent that can explore filesystems,
parse documents, and answer questions about their contents using
Google Gemini for decision-making and PyMuPDF for document parsing.
"""

from .app import (
    # Agent
    FsExplorerAgent,
    TokenUsage,
    # Workflow
    workflow,
    FsExplorerWorkflow,
    InputEvent,
    ExplorationEndEvent,
    ToolCallEvent,
    GoDeeperEvent,
    AskHumanEvent,
    HumanAnswerEvent,
    get_agent,
    reset_agent,
    # Models
    Action,
    ActionType,
    Tools,
)

__all__ = [
    # Agent
    "FsExplorerAgent",
    "TokenUsage",
    # Workflow
    "workflow",
    "FsExplorerWorkflow",
    "InputEvent",
    "ExplorationEndEvent",
    "ToolCallEvent",
    "GoDeeperEvent",
    "AskHumanEvent",
    "HumanAnswerEvent",
    "get_agent",
    "reset_agent",
    # Models
    "Action",
    "ActionType",
    "Tools",
]
