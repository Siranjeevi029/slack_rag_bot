"""Channel-scoped Qdrant retrieval with live Slack sources."""
import logging
import re
from datetime import datetime, timedelta, timezone
from urllib.error import URLError

from bot import config, store
from bot.llm import generate

IST = timezone(timedelta(hours=5, minutes=30))
ASSISTANT_RECALL = re.compile(
    r"\b(?:did|have|had)\s+(?:you|(?:the |slack history )?(?:bot|assistant))\s+(?:(?:previously|earlier)\s+)?"
    r"(?:say|said|tell|told|reply|replied|answer|answered|suggest|suggested|recommend|recommended|mention|mentioned)\b"
    r"|\b(?:you|the bot|the assistant)\s+(?:(?:previously|earlier)\s+)?(?:said|told|replied|answered|suggested|recommended|mentioned)\b"
    r"|\byour\s+(?:(?:last|earlier|previous|original)\s+)?(?:reply|answer|suggestion|recommendation)\b", re.I)
FIRST_POST = re.compile(
    r"\bwho\s+(?:(?P<verb>texted|messaged|posted|spoke|wrote|typed|tested)\s+(?:here\s+)?first"
    r"|(?:sent|posted|wrote)\s+the\s+(?:very\s+)?(?:first|earliest)\s+(?:text|message|post)"
    r"|was\s+(?:the\s+)?first\s+(?:person\s+)?to\s+(?:text|post|message|write))"
    r"(?:\s+(?:here|in\s+(?:(?:this|the)\s+)?channel))*"
    r"(?:[,;]?\s+(?:and\s+)?(?:include|show|give|with)\s+(?:the\s+|a\s+)?(?:source|link))?[?!. ]*$",
    re.I,
)

MESSAGE_LINK = (r"https?://(?:[\w-]+\.)*slack\.com/(?:archives/[\w-]+/p\d+"
                r"|client/[\w-]+/[\w-]+/thread/[\w.-]+)(?:\?[^\s<>|)\]]*)?")
POSTED_LINK = re.compile(rf"<{MESSAGE_LINK}(?:\|[^>]*)?>|\[[^\]\n]*\]\({MESSAGE_LINK}\)|{MESSAGE_LINK}", re.I)
SOURCE_ID = re.compile(r"\[S(\d+)\]")
LINK_NOUN = r"(?:links?|urls?|sources?|citations?|permalinks?)"


def wants_message_links(question):
    q = question.lower().replace("’", "'").strip(" \t\r\n?!.")
    if re.search(r"\b(?:no|without|omit|skip|hide|exclude|(?:don't|do not)(?:\s+\w+){0,3})\s+"
                 rf"(?:(?:any|the|slack|source|message)\s+)*{LINK_NOUN}\b", q):
        return False
    if re.fullmatch(rf"(?:(?:and|please|the|those|their|any)\s+)*{LINK_NOUN}(?:\s+please)?", q):
        return True
    return bool(re.search(
        r"\b(?:cite\b|(?:include|with|give|show|share|send|provide|list|what are|what were)\s+"
        r"(?:(?:me|us|your|the|a|some|slack|message|original)\s+)*(?:sources?(?!\s+code)|citations?|permalinks?)\b)"
        r"|\b(?:links?|urls?|permalinks?)\s+(?:me\s+)?(?:to|for|of)\b[^?!\n]{0,100}"
        r"\b(?:msgs?|messages?|posts?|threads?|discussions?|conversations?|(?:that|those|them)$)\b"
        r"|\b(?:send|give|show|include|share|provide|with|want|need)\s+(?:(?:me|us|the|a|their|those|slack|source|message|original)\s+)*"
        r"(?:links?|urls?)(?:\s+please)?$"
        r"|\b(?:give|send|share|show|list|include|want|need)\b[^?!\n]{0,80}\b(?:slack|msg|message|thread|post|source)\s+links?\b"
        r"|\b(?:show|share|find|open|take me to|point me to)\s+(?:(?:me|the|that|those|these)\s+)*original\s+(?:messages?|posts?|threads?)\b"
        r"|\bwhere (?:was|were|did|is)\b[^?!\n]{0,75}\b(?:posted|mentioned|discussed|said|say that|message|thread)\b", q))


def render_sources(text, urls):
    # Only this renderer creates permalinks, using IDs from this request's visible evidence.
    def verified_link(match):
        raw = re.search(MESSAGE_LINK, match[0], re.I)[0]
        for source_id, url in urls.items():
            if raw == url:
                return f"[S{source_id}]"
        return ""

    text = POSTED_LINK.sub(verified_link if urls else "", text)
    def replace(match):
        url = urls.get(match[1])
        return f"<{url}|source {match[1]}>" if url else ""
    text = SOURCE_ID.sub(replace, text)
    text = re.sub(r"(?im)^[ \t]*(?:sources?|citations?|references?|retrieved slack thread)\s*:\s*$", "", text)
    text = re.sub(r"[ \t]+([.,!?])", r"\1", text)
    return text.strip()


def load_prompts():
    parts = re.split(r"^=== (\w+) ===$", config.PROMPT_FILE.read_text(encoding="utf-8"), flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


class RAGBot:
    def __init__(self, identity=None):
        self.identity = identity or store.slack("auth.test")
        self.model = store.load_model()
        self.prompts = load_prompts()
        store.prepare()

    def ask(self, question, thread_text=None, *, channel=None, current_ts=None, asker=None):
        if channel is None and len(config.CHANNELS) == 1:
            channel = config.CHANNELS[0]
        if channel not in config.CHANNELS:
            return "Ask me in one of the indexed channels."
        show_links = wants_message_links(question)
        first_post = FIRST_POST.search(question.strip())
        if first_post:
            msg = store.first_human_message(channel, self.identity["user_id"])
            if msg is None:
                return "I couldn’t find a message from a person in the channel history I can see."
            when = datetime.fromtimestamp(float(msg["ts"]), IST).strftime("%d %b %Y at %H:%M:%S IST")
            author = store.display_name(msg["user"])
            link = self.identity["url"].rstrip("/") + f"/archives/{channel}/p" + msg["ts"].replace(".", "")
            answer = f"{author} sent the first message I can see in this channel on {when}."
            if show_links:
                answer += f" <{link}|Original message>"
            if (first_post["verb"] or "").lower() == "tested":
                return f"If you meant who texted first, {answer} If you meant a test, which one?"
            return answer
        query = f"{question}\n{thread_text[-800:]}" if thread_text else question
        preferred = "assistant" if ASSISTANT_RECALL.search(question) else "human"
        rows = store.live_evidence(self.model, self.identity, channel, query,
                                   current_ts=current_ts, preferred_role=preferred)
        if not rows and not thread_text:
            return "I couldn't find a matching message in this channel."
        if preferred == "assistant":
            rows.sort(key=lambda row: (row["role"] != "assistant", not row["matched"]))
        sources = []
        for i, row in enumerate(rows, 1):
            when = datetime.fromtimestamp(float(row["ts"]), IST).strftime("%Y-%m-%d %H:%M IST")
            body = store.evidence_text(row["text"], row["role"])
            sources.append(f"[S{i}] {when} {store.speaker_label(row['role'], row['author'])}: {body[:3000]}")
        context = "\n".join(sources)[:32000]
        now = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST (%A)")
        if asker:
            question = f"{asker} asks: {question}"
        if thread_text:
            prompt = self.prompts["ANSWER_THREAD"].format(channel_context=context, thread=thread_text[-8000:],
                                                         question=question, current_datetime=now)
        else:
            prompt = self.prompts["ANSWER"].format(context=context, question=question, current_datetime=now)
        if preferred == "assistant":
            prompt += ("\nThe user is asking about a prior assistant reply. Answer in first person "
                       "(for example, 'I said ...') using the message you wrote. A human source can "
                       "clarify or correct that reply, but cannot establish what you said. If there is "
                       "no relevant assistant reply, say so.")
        try:
            answer = generate(prompt, show_links=show_links)
        except (URLError, TimeoutError, ValueError, KeyError, IndexError) as exc:
            logging.warning("Generation unavailable (%s)", type(exc).__name__)
            answer = None
        if not answer:
            if not rows:
                return "The answer model is unavailable and I couldn't find a matching source."
            matches = sorted(rows, key=lambda row: (not row["matched"], row["role"] != preferred))[:4]
            excerpts = []
            for row in matches:
                body = render_sources(row["text"], {})[:300]
                link = f" <{row['url']}|Source>" if show_links else ""
                excerpts.append(f"• {store.speaker_label(row['role'], row['author'])}: {body}{link}")
            return "Matching Slack messages:\n" + "\n".join(excerpts)
        urls = {str(i): row["url"] for i, row in enumerate(rows, 1)
                if show_links and f"[S{i}]" in context}
        return render_sources(answer, urls) or "I couldn't find an answer in the channel history."


if __name__ == "__main__":
    bot = RAGBot()
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question:
            print(bot.ask(question))
