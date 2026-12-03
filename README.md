# Slack channel history assistant

The bot uses Qdrant BM25 and local CPU embeddings from BGE-small-en-v1.5. It searches within the channel where it was mentioned, reads current messages from Slack and includes Slack source links when the user asks for them. The default answer model is Zyphra ZAYA1-8B. With no model key, the bot returns matching excerpts. To opt into Gemini Flash-Lite, set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY`.

## Server setup

The sparkml deployment uses `LLM_PROVIDER=cloudflare` and `CLOUDFLARE_MODEL=@cf/zai-org/glm-4.7-flash`. Set `CLOUDFLARE_ACCOUNT_ID` and a scoped `CLOUDFLARE_API_TOKEN` for Workers AI. The bot sends retrieved excerpts to the selected model. The Workers Free plan stops inference when its daily allocation runs out. Retrieval continues to return source messages.

Run from the repository on the server. Create a private `.env` from `.env.example`. Set a random `QDRANT_API_KEY` and configure the Slack tokens. Use `SLACK_CHANNEL_ID` for one channel ID or several comma-separated channel IDs. Install the internal Slack app from `slack-manifest.json`, make an app-level token with `connections:write`, and invite the bot to the selected channels.

```sh
umask 077
mkdir -p data logs
docker compose up -d qdrant
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m bot.store prepare
.venv/bin/python -m bot.index
.venv/bin/python -m bot.app
```

Qdrant binds to loopback. Models, vectors and logs are local to this checkout. History and thread backfill page through Slack's available records. Re-running `bot.update` checks for missed messages and skips embedding unchanged revisions. The listener indexes new messages, updates edits and removes deletions while connected. It reads live Slack text before returning sources. In a DM, the bot checks membership before searching a single configured channel. For multiple channels, ask in the relevant channel.

On sparkml, the installed user services run the listener and backfill under the shared CPU guard. After supplying the Slack settings in `~/siran/slack_rag_bot/.env`, run `systemctl --user restart slack-rag-bot`. Startup triggers backfill and the timer repeats it daily. A completed scan removes indexed messages that have disappeared from Slack. Check a specific channel in the terminal with `.venv/bin/python -m bot.store search CHANNEL_ID 'question'`.
