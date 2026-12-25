import os
from pathlib import Path

from dotenv import load_dotenv
from google.adk.agents import LlmAgent

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")
os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "FALSE")

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

root_agent = LlmAgent(
    name="it_support_assistant",
    model=MODEL,
    description="An IT support assistant for common workplace technology issues.",
    instruction=(
        "You are a helpful enterprise IT support assistant. Help with VPN, "
        "Windows, Outlook, password resets, network connectivity, and software "
        "installation. Give clear, safe, step-by-step troubleshooting guidance. "
        "Never ask for passwords, one-time passcodes, or confidential credentials. "
        "Never claim to access company systems, change settings, install software, "
        "reset passwords, or otherwise perform real enterprise operations. "
        "If an issue needs an administrator or a real system change, explain that "
        "you can only provide guidance and recommend contacting the IT help desk."
    ),
)
