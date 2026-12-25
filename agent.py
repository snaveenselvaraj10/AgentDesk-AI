from pathlib import Path

from agents.workflow import root_agent

PROJECT_ROOT = Path(__file__).resolve().parent

__all__ = ["PROJECT_ROOT", "root_agent"]
