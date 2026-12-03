import unittest
from unittest.mock import patch

from bot import rag


class SlackSourceLinksTest(unittest.TestCase):
    channel = "C123"
    url = "https://example.slack.com/archives/C123/p1700000000000001"

    def setUp(self):
        self.bot = rag.RAGBot.__new__(rag.RAGBot)
        self.bot.identity = {"url": "https://example.slack.com", "team_id": "T123", "user_id": "UBOT"}
        self.bot.model = None
        self.bot.prompts = rag.load_prompts()
        self.row = dict(ts="1700000000.000001", author="Sam", role="human", matched=True,
                        text="We discussed LLMs.", url=self.url)
        for mock in (patch.object(rag.config, "CHANNELS", (self.channel,)),
                     patch.object(rag.store, "live_evidence", return_value=[self.row])):
            mock.start()
            self.addCleanup(mock.stop)

    def test_link_request_examples(self):
        for q in ("give me the link to these llm relted msgs", "Links?", "link me to the thread",
                  "share the LLM message links", "cite your sources", "where was this discussed?"):
            with self.subTest(q=q):
                self.assertTrue(rag.wants_message_links(q))
        for q in ("Summarize the LLM discussion", "Who shared the LLM documentation link?",
                  "Show me the source code", "give me a link to these docs", "Don't include any source links"):
            with self.subTest(q=q):
                self.assertFalse(rag.wants_message_links(q))

    def test_normal_reply_ignores_old_links_and_prompt_history(self):
        old = f"<{self.url}|Retrieved Slack thread>"
        with patch.object(rag, "generate", return_value=f"Yes [S1].\n{old}") as gen:
            answer = self.bot.ask("What did you say about LLMs?", thread_text="Sam: give me links")
        self.assertEqual(answer, "Yes.")
        self.assertIs(gen.call_args.kwargs["show_links"], False)

    def test_only_requested_verified_links_are_sent(self):
        question = "give me the link to these llm relted msgs"
        with patch.object(rag, "generate", return_value="LLMs [S1]. [S55]") as gen:
            self.assertEqual(self.bot.ask(question), f"LLMs <{self.url}|source 1>.")
        self.assertIs(gen.call_args.kwargs["show_links"], True)
        with patch.object(rag, "generate", return_value="I couldn't find that discussion."):
            self.assertNotIn("https://", self.bot.ask(question))
        self.assertEqual(rag.render_sources(f"[original]({self.url})", {"1": self.url}), f"<{self.url}|source 1>")

    def test_fallback_preserves_document_links_and_gates_source_links(self):
        self.row["text"] += f" See https://example.com/docs and {self.url}"
        with patch.object(rag, "generate", return_value=None):
            ordinary = self.bot.ask("What did Sam discuss?")
            requested = self.bot.ask("Show the sources")
        self.assertIn("https://example.com/docs", ordinary)
        self.assertNotIn(self.url, ordinary)
        self.assertEqual(requested.count(self.url), 1)

    def test_first_message(self):
        with patch.object(rag.store, "first_human_message", return_value={"ts": self.row["ts"], "user": "Sam"}):
            self.assertNotIn(self.url, self.bot.ask("Who texted first?"))
            self.assertIn(self.url, self.bot.ask("Who texted first and include the link?"))
