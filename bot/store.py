"""Backfill one invited Slack channel and retrieve live evidence from that channel."""

import argparse
import json
import os
import re
import sys
import textwrap
import time
from datetime import datetime
from functools import lru_cache
from zoneinfo import ZoneInfo
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import NAMESPACE_URL, uuid5
from filelock import FileLock

from bot import config


COLLECTION = "slack_messages_bge_small_en_v15_v1"
MODEL = "BAAI/bge-small-en-v1.5"
SCHEMA = {
    "vectors": {
        "semantic": {
            "size": 384,
            "distance": "Cosine",
            "multivector_config": {"comparator": "max_sim"},
        }
    },
    "sparse_vectors": {"keywords": {"modifier": "idf"}},
}
WRITE_LOCK = FileLock(str(config.DATA_DIR / ".qdrant-write.lock"))


class SlackError(RuntimeError):
    pass


def load_model():
    from fastembed import TextEmbedding
    return TextEmbedding(model_name=MODEL, cache_dir=str(config.DATA_DIR / "models"),
                         threads=1, providers=["CPUExecutionProvider"])


@lru_cache(maxsize=4096)
def display_name(uid):
    if not uid or not uid.startswith(("U", "W")):
        return uid or "Unknown"
    try:
        profile = slack("users.info", user=uid)["user"]["profile"]
        return profile.get("display_name") or profile.get("real_name") or uid
    except SlackError as exc:
        if str(exc) in ("user_not_found", "missing_scope", "user_not_visible"):
            return uid
        raise


def slack(method, **params):
    request = Request(
        f"https://slack.com/api/{method}?" + urlencode(params),
        headers={"Authorization": "Bearer " + os.environ["SLACK_BOT_TOKEN"]},
    )
    while True:
        try:
            with urlopen(request, timeout=30) as response:
                result = json.load(response)
            break
        except HTTPError as error:
            if error.code != 429:
                raise
            time.sleep(max(1, int(error.headers.get("Retry-After", "60"))))
    if not result["ok"]:
        raise SlackError(result["error"])
    return result


def messages(method, channel, **params):
    cursor = ""
    while True:
        page = slack(method, channel=channel, limit=100, cursor=cursor, **params)
        yield from page["messages"]
        if page.get("is_limited"):
            print("Slack reports a history visibility limit for this channel.", file=sys.stderr)
        next_cursor = page.get("response_metadata", {}).get("next_cursor", "")
        if not next_cursor and not page.get("has_more"):
            return
        if not next_cursor or cursor == next_cursor:
            raise RuntimeError(f"Incomplete pagination on {method} for {channel}")
        cursor = next_cursor


def qdrant(method, path, body=None):
    port = int(os.environ.get("QDRANT_PORT", "16333"))
    request = Request(
        f"http://127.0.0.1:{port}/collections/{COLLECTION}{path}",
        data=None if body is None else json.dumps(body).encode(),
        method=method,
        headers={"api-key": os.environ["QDRANT_API_KEY"], "Content-Type": "application/json"},
    )
    with urlopen(request, timeout=90) as response:
        return json.load(response)["result"]


def prepare():
    if not qdrant("GET", "/exists")["exists"]:
        try:
            qdrant("PUT", "", SCHEMA)
        except HTTPError as error:
            if error.code != 409:
                raise
    current = qdrant("GET", "")["config"]["params"]
    dense = current["vectors"]["semantic"]
    sparse = current["sparse_vectors"]["keywords"]
    settings = (dense["size"], dense["distance"], dense["multivector_config"]["comparator"], sparse["modifier"])
    if settings != (384, "Cosine", "max_sim", "idf"):
        raise RuntimeError("The existing Slack collection has an incompatible vector schema.")
    for field in ("team", "channel"):
        qdrant("PUT", "/index?wait=true", {"field_name": field, "field_schema": "keyword"})


def indexable_message(message):
    return (
        message.get("type") == "message"
        and message.get("subtype") in (None, "file_share", "me_message", "thread_broadcast", "bot_message")
        and bool(message.get("text", "").strip())
    )


def speaker(message, identity):
    user, bot = message.get("user"), message.get("bot_id")
    if user == identity["user_id"] or (bot and bot == identity.get("bot_id")):
        return "assistant", identity["user_id"]
    if bot or message.get("app_id") or message.get("subtype") == "bot_message":
        return "other_bot", user or bot or message.get("app_id")
    return ("human" if user else "unknown"), user


def speaker_label(role, author):
    if role == "assistant":
        return "Slack History Assistant (assistant)"
    return f"{display_name(author)} ({role.replace('_', ' ')})"


def evidence_text(text, role):
    if role == "assistant":
        # Old source footers describe a previous answer. This answer gets fresh citations.
        text = re.sub(r"\s*<https?://[^>|]+/archives/[^>|]+\|(?:source(?: \d+)?|Retrieved Slack thread|Original message)>",
                      "", text, flags=re.I)
    return text.strip()


def history(channel):
    for parent in messages("conversations.history", channel):
        yield parent
        if parent.get("reply_count", 0) and parent.get("thread_ts", parent["ts"]) == parent["ts"]:
            for reply in messages("conversations.replies", channel, ts=parent["ts"]):
                if reply["ts"] != parent["ts"]:
                    yield reply


def first_human_message(channel, bot_user):
    def human_text(m):
        return (m.get("type") == "message" and m.get("user") and m["user"] != bot_user
                and not m.get("bot_id") and m.get("subtype") in (None, "me_message", "file_share", "thread_broadcast")
                and bool(m.get("text", "").strip()))

    first = None
    threads = []
    for msg in messages("conversations.history", channel):
        if human_text(msg) and (first is None or msg["ts"] < first["ts"]):
            first = msg
        if msg.get("reply_count") and msg.get("thread_ts", msg["ts"]) == msg["ts"]:
            threads.append(msg["ts"])
    # Replies are always newer than their parent. Only older roots can change the answer.
    for root in sorted(threads):
        if first and root >= first["ts"]:
            break
        for msg in messages("conversations.replies", channel, ts=root):
            if human_text(msg) and (first is None or msg["ts"] < first["ts"]):
                first = msg
    return first


def point_id(team, channel, ts):
    return str(uuid5(NAMESPACE_URL, f"slack:{team}:{channel}:{ts}"))


def lexical(text):
    return {"text": text, "model": "Qdrant/bm25"}


@WRITE_LOCK
def upsert_batch(model, identity, channel, batch):
    team = identity["team_id"]
    ids = [point_id(team, channel, message["ts"]) for message in batch]
    existing = qdrant("POST", "/points", {"ids": ids, "with_payload": ["revision", "role", "author"], "with_vector": False})
    existing = {row["id"]: row["payload"] for row in existing}
    points = []
    for message, ident in zip(batch, ids):
        body = message["text"]
        ts = message["ts"]
        revision = message.get("edited", {}).get("ts", ts)
        role, author = speaker(message, identity)
        saved = existing.get(ident, {})
        prior = saved.get("revision", "")
        if prior > revision or (prior == revision and saved.get("role") == role and saved.get("author") == author):
            continue
        day = datetime.fromtimestamp(float(ts), ZoneInfo("Asia/Kolkata")).date()
        label = f"{day} {speaker_label(role, author)}: "
        passages = [label + part for part in textwrap.wrap(body, width=420, break_long_words=True)]
        vectors = [v.tolist() for v in model.passage_embed(passages, batch_size=8)]
        points.append({
            "id": ident,
            "vector": {"semantic": vectors, "keywords": lexical(label + body)},
            "payload": {
                "team": team, "channel": channel, "ts": ts,
                "revision": revision, "role": role, "author": author,
                "thread": message.get("thread_ts", ts),
            },
        })
    if points:
        qdrant("PUT", "/points?wait=true", {"points": points})


@WRITE_LOCK
def remove_message(team, channel, ts):
    qdrant("POST", "/points/delete?wait=true", {"points": [point_id(team, channel, ts)]})


def backfill(model, identity, channel):
    team = identity["team_id"]
    prepare()
    # Only prune records seen before this scan, after every Slack page succeeds.
    remaining = {}
    offset = None
    while True:
        page = qdrant("POST", "/points/scroll", {
            "filter": channel_filter(team, channel), "limit": 256,
            "offset": offset, "with_payload": ["revision"], "with_vector": False,
        })
        remaining.update((row["id"], row["payload"].get("revision")) for row in page["points"])
        offset = page["next_page_offset"]
        if offset is None:
            break
    batch = []
    count = 0
    for message in history(channel):
        if indexable_message(message):
            remaining.pop(point_id(team, channel, message["ts"]), None)
            batch.append(message)
        if len(batch) == 16:
            upsert_batch(model, identity, channel, batch)
            count += len(batch)
            batch.clear()
    if batch:
        upsert_batch(model, identity, channel, batch)
        count += len(batch)
    stale_ids = list(remaining)
    for start in range(0, len(stale_ids), 128):
        with WRITE_LOCK:
            current = qdrant("POST", "/points", {"ids": stale_ids[start:start + 128], "with_payload": ["revision"]})
            stale = [row["id"] for row in current if row["payload"].get("revision") == remaining[row["id"]]]
            if stale:
                qdrant("POST", "/points/delete?wait=true", {"points": stale})
    return count


def channel_filter(team, channel):
    return {"must": [
        {"key": "team", "match": {"value": team}},
        {"key": "channel", "match": {"value": channel}},
    ]}


def candidates(model, team, channel, question, limit=8, *, current_ts=None, preferred_role="human"):
    scope = channel_filter(team, channel)
    if current_ts:
        scope["must_not"] = [{"has_id": [point_id(team, channel, current_ts)]}]
    dense = next(iter(model.query_embed(question))).tolist()
    searches = [
        {"using": name, "query": vector, "filter": search_scope, "limit": limit * 4, "with_payload": True}
        for search_scope in (scope, {**scope, "must": [*scope["must"], {"key": "role", "match": {"value": preferred_role}}]})
        for name, vector in (("semantic", [dense]), ("keywords", lexical(question)))
    ]
    # Identifiers benefit from exact matches. For prose, prefer semantic similarity
    # so a single shared word cannot overshadow a strong paraphrase.
    weights = [1.0, 2.0] if re.search(r"\b[A-Za-z][\w]*[-_]\d+\b", question) else [2.0, 1.0]
    rankings = qdrant("POST", "/points/query/batch", {"searches": searches})
    scores = {}
    payloads = {}
    preferred_scores = {}
    for idx, result in enumerate(rankings):
        ranking = scores if idx < 2 else preferred_scores
        weight = weights[idx % 2]
        for rank, point in enumerate(result["points"], start=1):
            ident = point["id"]
            ranking[ident] = ranking.get(ident, 0) + weight / (2 + rank)
            payloads[ident] = point["payload"]
    preferred = sorted(preferred_scores, key=lambda ident: (-preferred_scores[ident], ident))[:min(3, limit)]
    best = list(dict.fromkeys(preferred + sorted(scores, key=lambda ident: (-scores[ident], ident))))[:limit]
    return [payloads[ident] for ident in best]


def thread_context(channel, root, wanted, current_ts):
    parent = previous = None
    follow = False
    selected = {}
    for msg in messages("conversations.replies", channel, ts=root):
        if not indexable_message(msg) or msg["ts"] == current_ts:
            continue
        if msg["ts"] == root:
            parent = msg
        matched = msg["ts"] in wanted
        if matched:
            for item in (parent, previous):
                if item:
                    selected[item["ts"]] = item
        if matched or follow:
            selected[msg["ts"]] = msg
        previous, follow = msg, matched
    return [selected[ts] for ts in sorted(selected)]


def live_evidence(model, identity, channel, question, *, current_ts=None, preferred_role="human"):
    hits = candidates(model, identity["team_id"], channel, question, current_ts=current_ts, preferred_role=preferred_role)
    threads = {}
    for hit in hits:
        threads.setdefault(hit["thread"], set()).add(hit["ts"])
    evidence = []
    for root, wanted in threads.items():
        try:
            visible = thread_context(channel, root, wanted, current_ts)
        except SlackError as error:
            if str(error) in ("thread_not_found", "message_not_found"):
                continue
            raise
        for msg in visible:
            role, author = speaker(msg, identity)
            path = "archives/{}/p{}".format(channel, msg["ts"].replace(".", ""))
            evidence.append({
                "ts": msg["ts"], "thread": root,
                "role": role, "author": author,
                "matched": msg["ts"] in wanted,
                "text": msg["text"], "url": identity["url"].rstrip("/") + "/" + path,
            })
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="create or verify the Qdrant collection")
    commands.add_parser("backfill").add_argument("channel")
    search = commands.add_parser("search")
    search.add_argument("channel")
    search.add_argument("question")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
        return
    identity = slack("auth.test")
    model = load_model()
    if args.command == "backfill":
        count = backfill(model, identity, args.channel)
        print(f"Indexed {count} visible message records from {args.channel}.")
    else:
        results = live_evidence(model, identity, args.channel, args.question)
        print(json.dumps(results, ensure_ascii=False, indent=2))


def sync_configured():
    if not config.CHANNELS:
        raise SystemExit("Set SLACK_CHANNEL_ID to the channel ID(s) to index.")
    identity = slack("auth.test")
    model = load_model()
    for channel in config.CHANNELS:
        count = backfill(model, identity, channel)
        print(f"{channel}: checked {count} visible messages", flush=True)


if __name__ == "__main__":
    main()
