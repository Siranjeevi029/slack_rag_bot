"""Index configured channels and their visible threads in Qdrant."""
from bot.store import sync_configured


if __name__ == "__main__":
    sync_configured()
