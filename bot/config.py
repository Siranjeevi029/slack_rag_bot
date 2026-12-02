"""Runtime configuration for the internal Slack app."""
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env", override=True)
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
MESSAGES_MD = DATA_DIR / "messages.md"
PROMPT_FILE = ROOT / "codex_prompt.txt"
SLACK_BOT_TOKEN = os.getenv("SLACK_BOT_TOKEN", "").strip()
SLACK_APP_TOKEN = os.getenv("SLACK_APP_TOKEN", "").strip()
CHANNELS = tuple(dict.fromkeys(c.strip() for c in os.getenv("SLACK_CHANNEL_ID", "").split(",") if c.strip()))
