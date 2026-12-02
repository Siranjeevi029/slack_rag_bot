"""Slack bot (Socket Mode).

Behaviour:
  - @mention in a channel        -> reply in a thread (handled by app_mention event).
  - @mention inside a thread      -> reply in that thread with thread context.
  - Non-mention reply in a thread the bot already participated in -> reply there
    with the whole thread as context (handled by message event).
  - DM                            -> always reply.

Thread "tracking" is stateless: fetch the thread and check whether the bot's own
user id appears in it. The thread itself is the memory (stored in Slack).
"""
import re
import logging
from concurrent.futures import ThreadPoolExecutor

from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler

from bot import config, store
from bot.rag import RAGBot

# Own message events must reach the indexer. Reply handlers below accept only human input.
app = App(token=config.SLACK_BOT_TOKEN, ignoring_self_events_enabled=False,
          listener_executor=ThreadPoolExecutor(max_workers=1))
identity = app.client.auth_test()
bot = RAGBot(identity)
BOT_USER_ID = identity["user_id"]

MENTION_RE = re.compile(r"<@[A-Z0-9]+>")
_name_cache: dict[str, str] = {}


def _name(client, uid: str) -> str:
    if uid == BOT_USER_ID:
        return "Assistant"
    if uid in _name_cache:
        return _name_cache[uid]
    try:
        prof = client.users_info(user=uid)["user"]["profile"]
        nm = prof.get("display_name") or prof.get("real_name") or uid
    except Exception:  # noqa: BLE001
        nm = uid
    _name_cache[uid] = nm
    return nm


def _clean(text: str) -> str:
    return MENTION_RE.sub("", text or "").strip()


def _resolve(client, text: str) -> str:
    """Replace <@USERID> with display names; strip bot self-mention only."""
    def replacer(m):
        uid = m.group(0)[2:-1]  # strip <@ and >
        if uid == BOT_USER_ID:
            return ""
        return _name(client, uid)
    return MENTION_RE.sub(replacer, text or "").strip()


def _format_thread(client, messages, current_ts) -> str:
    lines = []
    for m in messages:
        if not store.indexable_message(m) or m["ts"] == current_ts:
            continue
        role, author = store.speaker(m, identity)
        body = _resolve(client, store.evidence_text(m["text"], role))
        if body:
            lines.append(f"{store.speaker_label(role, author)}: {body}")
    return "\n".join(lines)


def _reply(event, channel: str, thread_text: str | None = None, client=None) -> str:
    text = event.get("text", "")
    q = _resolve(client, text) if client else _clean(text)
    if not q and not thread_text:
        return "Ask me something about the channel history. e.g. *what blogs are pending?*"
    try:
        return bot.ask(q, thread_text=thread_text, channel=channel, current_ts=event["ts"],
                       asker=store.display_name(event["user"]))
    except Exception as e:  # noqa: BLE001
        logging.warning("Retrieval failed (%s)", type(e).__name__)
        return "I couldn't retrieve the channel history right now."


def _send(say, text: str, thread_ts: str | None = None) -> None:
    """Send answer, splitting into chunks if > 3900 chars to avoid Slack limits."""
    limit = 3900
    kwargs = {"unfurl_links": False, "unfurl_media": False}
    if thread_ts:
        kwargs["thread_ts"] = thread_ts
    if len(text) <= limit:
        say(text=text, **kwargs)
        return
    # try paragraph breaks, then line breaks, then hard-split
    parts = []
    current = ""
    separators = ["\n\n", "\n"]
    lines = text.split("\n")
    for line in lines:
        candidate = (current + "\n" + line) if current else line
        if len(candidate) <= limit:
            current = candidate
        else:
            if current:
                parts.append(current)
            # if single line itself > limit, hard split it
            while len(line) > limit:
                parts.append(line[:limit])
                line = line[limit:]
            current = line
    if current:
        parts.append(current)
    for part in parts:
        say(text=part, **kwargs)


def _reply_in_thread(client, channel: str, thread_ts: str, event, say):
    replies = store.messages("conversations.replies", channel, ts=thread_ts)
    thread_text = _format_thread(client, replies, event["ts"])
    _send(say, _reply(event, channel, thread_text=thread_text, client=client), thread_ts=thread_ts)


def _bot_ids(context) -> set:
    """All ids that count as 'the bot': what we post as + what we're mentioned as."""
    ids = {BOT_USER_ID}
    if context and context.get("bot_user_id"):
        ids.add(context["bot_user_id"])
    return ids


@app.event("app_mention")
def on_mention(event, say, client):
    if store.speaker(event, identity)[0] != "human":
        return
    channel = event["channel"]
    if channel not in config.CHANNELS:
        _send(say, "Ask me in one of the indexed channels.", thread_ts=event["ts"])
        return
    thread_ts = event.get("thread_ts")
    if thread_ts:
        _reply_in_thread(client, channel, thread_ts, event, say)
    else:
        _send(say, _reply(event, channel, client=client), thread_ts=event["ts"])


def _member(client, channel, user):
    cursor = ""
    while True:
        response = client.conversations_members(channel=channel, cursor=cursor, limit=200)
        if user in response["members"]:
            return True
        cursor = response.get("response_metadata", {}).get("next_cursor")
        if not cursor:
            return False


@app.event("message")
def on_message(event, say, client, context):
    channel = event["channel"]
    if channel in config.CHANNELS:
        subtype = event.get("subtype")
        if subtype == "message_deleted":
            store.remove_message(identity["team_id"], channel, event["deleted_ts"])
            return
        message = event["message"] if subtype == "message_changed" else event
        if store.indexable_message(message):
            store.upsert_batch(bot.model, identity, channel, [message])
        elif subtype == "message_changed":
            store.remove_message(identity["team_id"], channel, message["ts"])
        if subtype == "message_changed":
            return
    elif event.get("channel_type") != "im":
        return
    if event.get("subtype") or store.speaker(event, identity)[0] != "human":
        return
    bot_ids = _bot_ids(context)
    user = event.get("user")
    if not user or user in bot_ids:
        return

    text = event.get("text", "")

    # Mentions are handled by the app_mention event -> avoid double reply
    if event.get("channel_type") != "im" and any(f"<@{bid}>" in text for bid in bot_ids):
        return

    # Direct message -> always answer
    if event.get("channel_type") == "im":
        if len(config.CHANNELS) == 1 and _member(client, config.CHANNELS[0], user):
            _send(say, _reply(event, config.CHANNELS[0], client=client))
        else:
            _send(say, "Ask me in the indexed channel you want to search.")
        return

    # Non-mention reply in a thread -> answer only if bot already participated
    thread_ts = event.get("thread_ts")
    if thread_ts:
        replies = list(store.messages("conversations.replies", channel, ts=thread_ts))
        if any(store.speaker(m, identity)[0] == "assistant" for m in replies):
            thread_text = _format_thread(client, replies, event["ts"])
            _send(say, _reply(event, channel, thread_text=thread_text, client=client), thread_ts=thread_ts)


def main():
    print(f"Bot starting (Socket Mode), bot user = {BOT_USER_ID} ... Ctrl+C to stop.")
    SocketModeHandler(app, config.SLACK_APP_TOKEN).start()


if __name__ == "__main__":
    main()
