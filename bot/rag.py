"""Channel-scoped Qdrant retrieval with live Slack sources."""
import logging
import re
from datetime import datetime, timedelta, timezone
from urllib.error import URLError

from bot import config, store
from bot.llm import generate

IST = timezone(timedelta(hours=5, minutes=30))


def load_prompts():
    parts = re.split(r"^=== (\w+) ===$", config.PROMPT_FILE.read_text(encoding="utf-8"), flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


class RAGBot:
    def __init__(self, identity=None):
        self.identity = identity or store.slack("auth.test")
        self.model = store.load_model()
        self.prompts = load_prompts()
        store.prepare()

    def ask(self, question, thread_text=None, *, channel=None):
        if channel is None and len(config.CHANNELS) == 1:
            channel = config.CHANNELS[0]
        if channel not in config.CHANNELS:
            return "Ask me in one of the indexed channels."
        query = f"{question}\n{thread_text[-800:]}" if thread_text else question
        rows = store.live_evidence(self.model, self.identity["team_id"], channel, query,
                                   self.identity["url"], self.identity["user_id"])
        if not rows and not thread_text:
            return "I couldn't find a matching message in this channel."
        sources = []
        for i, row in enumerate(rows, 1):
            when = datetime.fromtimestamp(float(row["ts"]), IST).strftime("%Y-%m-%d %H:%M IST")
            sources.append(f"[S{i}] {when} {store.display_name(row['author'])}: {row['text'][:3000]}")
        context = "\n".join(sources)[:32000]
        now = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST (%A)")
        if thread_text:
            prompt = self.prompts["ANSWER_THREAD"].format(channel_context=context, thread=thread_text[-8000:],
                                                         question=question, current_datetime=now)
        else:
            prompt = self.prompts["ANSWER"].format(context=context, question=question, current_datetime=now)
        try:
            answer = generate(prompt)
        except (URLError, TimeoutError, ValueError, KeyError, IndexError) as exc:
            logging.warning("Generation unavailable (%s)", type(exc).__name__)
            answer = None
        if not answer:
            if not rows:
                return "The answer model is unavailable and I couldn't find a matching source."
            matches = sorted(rows, key=lambda row: not row["matched"])[:4]
            return "Matching Slack messages:\n" + "\n".join(
                f"• <{r['url']}|Source> {store.display_name(r['author'])}: {r['text'][:300]}" for r in matches)
        def cite(match):
            n = int(match.group(1))
            if 1 <= n <= len(rows) and f"[S{n}]" in context:
                return f"<{rows[n-1]['url']}|source {n}>"
            return ""
        answer = re.sub(r"\[S(\d+)\]", cite, answer)
        if rows and not any(row["url"] in answer for row in rows):
            best = next((row for row in rows if row["matched"]), rows[0])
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
