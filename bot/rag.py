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
        first_post = FIRST_POST.search(question.strip())
        if first_post:
            msg = store.first_human_message(channel, self.identity["user_id"])
            if msg is None:
                return "I couldn’t find a message from a person in the channel history I can see."
            when = datetime.fromtimestamp(float(msg["ts"]), IST).strftime("%d %b %Y at %H:%M:%S IST")
            author = store.display_name(msg["user"])
            link = self.identity["url"].rstrip("/") + f"/archives/{channel}/p" + msg["ts"].replace(".", "")
            answer = f"{author} sent the first message I can see in this channel on {when}. <{link}|Original message>"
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
                       "(for example, 'I said ...') and cite the message you wrote. A human source can "
                       "clarify or correct that reply, but cannot establish what you said. If there is "
                       "no relevant assistant reply, say so.")
        try:
            answer = generate(prompt)
        except (URLError, TimeoutError, ValueError, KeyError, IndexError) as exc:
            logging.warning("Generation unavailable (%s)", type(exc).__name__)
            answer = None
        if not answer:
            if not rows:
                return "The answer model is unavailable and I couldn't find a matching source."
            matches = sorted(rows, key=lambda row: (not row["matched"], row["role"] != preferred))[:4]
            return "Matching Slack messages:\n" + "\n".join(
                f"• <{r['url']}|Source> {store.speaker_label(r['role'], r['author'])}: {r['text'][:300]}" for r in matches)
        def cite(match):
            n = int(match.group(1))
            if 1 <= n <= len(rows) and f"[S{n}]" in context:
                return f"<{rows[n-1]['url']}|source {n}>"
            return ""
        answer = re.sub(r"\[S(\d+)\]", cite, answer)
        if rows and not any(row["url"] in answer for row in rows):
            best = min(rows, key=lambda row: (not row["matched"], row["role"] != preferred))
            answer += f"\n<{best['url']}|Retrieved Slack thread>"
        return answer


if __name__ == "__main__":
    bot = RAGBot()
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question:
            print(bot.ask(question))
