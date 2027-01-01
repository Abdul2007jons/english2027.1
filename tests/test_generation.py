"""Offline regression suite. Run from the repo root with python -m unittest discover -s tests -v."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

# Exercise real AI parsing, Telegram payload construction, formatting and JSON history.
# Neither the scheduler nor local credentials are needed.
with patch.dict(sys.modules, {"apscheduler.schedulers.asyncio": Mock()}), \
     patch("dotenv.load_dotenv"), patch.dict(os.environ, {
         "BOT_TOKEN": "offline", "CHANNEL_ID": "offline",
         "OPENROUTER_API_KEY": "offline", "OPENROUTER_API_KEY_2": "offline",
     }):
    import bot
    import topic_history


LESSON = """TOPIC_TITLE: 🌧 Weather & travel
TARGET_ITEMS: Drizzle, Downpour, Gust
LESSON:
Discard this hook
3 Distinct Core Teachings
• **Drizzle** — Light rain.
  ✍️ _We cycled through drizzle._ 🚲
  ❌ **Don't say:** _A small rain fell._
  ✅ **Instead say:** _It drizzled._

• **Downpour** — Heavy rain.
  ✍️ _A downpour flooded the street._ 🌊
  ❌ **Don't say:** _A big rain began._
  ✅ **Instead say:** _A downpour began._

• **Gust** — A burst of wind.
  ✍️ _A gust caught my hat._ 🎩
  ❌ **Don't say:** _A quick wind blew._
  ✅ **Instead say:** _A gust blew._

💡 **Pro Tip & Memory Hack:**
Think of droplets for drizzle.
💬 **Your Turn:** Write an example!
🏷️ #Weather"""
QUIZ = """QUESTION: The engineer insisted .... checking the equipment. 🤔
CORRECT: on
INCORRECT 1: in
INCORRECT 2: for
EXPLANATION: 💡 Use insist on before a gerund."""
FRESH = """QUESTION: Our neighbours have lived abroad .... April. 🤔
CORRECT: since
INCORRECT 1: for
INCORRECT 2: during
EXPLANATION: 💡 Use since for a starting point."""
OK = {"ok": True, "result": {"message_id": 123}}
FAIL = {"ok": False, "error": "offline rejection"}


# Expected hashes come from the unmodified Dec 31 formatter at 57e05c0.
# These cover the full HTML, including whitespace, dividers and all footer links.
def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


class GenerationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = str(Path(tmp.name) / "history.json")
        self.start_patch(patch.object(topic_history, "TOPIC_HISTORY_FILE", self.path))
        self.network = self.start_patch(patch("urllib.request.urlopen", side_effect=AssertionError("offline")))
        self.start_patch(patch.object(bot, "AsyncIOScheduler"))
        self.start_patch(patch.object(bot.logger, "disabled", True))
        self.start_patch(patch.object(bot, "LESSON_MAX_RETRIES", 3))
        self.start_patch(patch.object(bot, "TEST_MAX_RETRIES", 3))
        self.bot = bot.EnglishBot()
        self.history = self.bot.topic_history
        self.client = self.bot.ai_client
        self.ai = self.start_patch(patch.object(self.client, "_get_ai_response", return_value=None))
        self.telegram = self.start_patch(patch.object(self.bot.telegram, "_make_request", return_value=OK))

    def start_patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def tearDown(self):
        self.network.assert_not_called()

    def seed_lesson(self):
        self.history.add_lesson_entry("Earlier", "• **Drizzle**", target_items=["Drizzle"])

    def seed_quiz(self):
        item = self.client._parse_test(QUIZ)
        self.history.add_test_entry("Earlier", item["question"], item["answer"])

    async def test_lesson_exhausted_retries(self):
        self.seed_lesson()
        self.ai.return_value = LESSON
        await self.bot.send_lesson()
        self.assertEqual(self.ai.call_count, 3)
        self.telegram.assert_not_awaited()
        self.assertEqual((len(self.history.history), self.bot.post_count), (1, 0))

    async def check_exhausted_quiz(self, mode):
        self.seed_quiz()
        self.ai.return_value = QUIZ
        await self.bot.send_test(mode)
        self.assertEqual(self.ai.call_count, 3)
        self.telegram.assert_not_awaited()
        self.assertEqual((len(self.history.tests_history), self.bot.test_count), (1, 0))
        self.assertIsNone(self.bot.current_test)
        self.assertFalse(self.bot.active_tests)

    async def test_poll_exhausted_retries(self):
        await self.check_exhausted_quiz("poll")

    async def test_inline_exhausted_retries(self):
        await self.check_exhausted_quiz("inline")

    async def test_lesson_duplicate_then_empty(self):
        self.seed_lesson()
        old = self.client._parse_lesson(LESSON)
        with patch.object(self.client, "generate_lesson", side_effect=[old, None, {}]) as generate:
            await self.bot.send_lesson()
        self.assertEqual(generate.await_count, 3)
        self.telegram.assert_not_awaited()

    async def test_quiz_duplicate_then_empty(self):
        self.seed_quiz()
        old = self.client._parse_test(QUIZ)
        with patch.object(self.client, "generate_test", side_effect=[old, None, {}]) as generate:
            await self.bot.send_test()
        self.assertEqual(generate.await_count, 3)
        self.telegram.assert_not_awaited()

    async def test_lesson_last_attempt_and_retry_context(self):
        self.seed_lesson()
        self.ai.side_effect = [LESSON, LESSON, LESSON.replace("Drizzle", "Mist")]
        with patch.object(self.history, "get_lesson_memory_context",
                          wraps=self.history.get_lesson_memory_context) as context:
            await self.bot.send_lesson()
        self.assertEqual([c.args[1] for c in self.ai.call_args_list], [0.75, 0.85, 0.92])
        self.assertIn("Drizzle", context.call_args.kwargs["extra_forbidden"])
        self.telegram.assert_awaited_once()
        self.assertIn("<b>Mist</b>", self.telegram.await_args.args[1]["text"])
        self.assertEqual(self.history.history[-1]["target_items"], ["Mist", "Downpour", "Gust"])
        self.assertEqual(self.bot.post_count, 1)

    async def test_quiz_last_attempt_and_poll_answer(self):
        self.seed_quiz()
        self.ai.side_effect = [QUIZ, QUIZ, FRESH]
        await self.bot.send_test()
        self.assertEqual([c.args[1] for c in self.ai.call_args_list], [0.75, 0.85, 0.92])
        self.assertIn("REJECTED DUPLICATES", self.ai.call_args.args[0][-1]["content"])
        self.telegram.assert_awaited_once()
        method, payload = self.telegram.await_args.args
        self.assertEqual((method, payload["type"]), ("sendPoll", "quiz"))
        self.assertEqual(payload["question"], self.client._parse_test(FRESH)["question"])
        self.assertEqual(payload["options"][payload["correct_option_id"]], "since")
        self.assertEqual(self.history.tests_history[-1]["answer"], "since")
        self.assertEqual((self.bot.test_count, self.bot.test_message_id), (1, 123))

    async def test_emergency_lesson_persists_and_blocks_after_restart(self):
        await self.bot.send_lesson()
        self.bot.topic_history = topic_history.TopicHistory(self.path)
        await self.bot.send_lesson()
        self.telegram.assert_awaited_once()
        history = self.bot.topic_history
        self.assertEqual((self.bot.post_count, len(history.history)), (1, 1))
        entry = history.history[0]
        self.assertEqual(entry["category"], "Vocabulary")
        self.assertEqual(entry["topic"], "💡 Power Words: Replace 'Very Tired'")
        self.assertEqual(history.get_recent_topics(), [entry["topic"]])
        self.assertEqual(set(history.taught_items_meta), {"exhausted", "drained", "worn out"})
        self.assertEqual(digest(self.telegram.await_args.args[1]["text"]), "aba19cb9415ac20e1581b6478d8fa0dd54a0ac8c9e3fc71d4572ef2d578e274f")

    async def test_emergency_lesson_overlapping_one_word_is_blocked(self):
        self.history.add_lesson_entry("Old", "• **Drained**", target_items=["Drained"])
        await self.bot.send_lesson()
        self.telegram.assert_not_awaited()
        self.assertEqual(len(self.history.history), 1)

    async def test_emergency_quiz_persists_across_modes_and_restart(self):
        await self.bot.send_test("inline")
        self.bot.topic_history = topic_history.TopicHistory(self.path)
        await self.bot.send_test("poll")
        self.telegram.assert_awaited_once()
        self.assertEqual(self.bot.test_count, 1)
        self.assertEqual([t["answer"] for t in self.bot.topic_history.tests_history], ["meeting"])

    async def test_rejected_fallback_can_be_followed_by_fresh_content(self):
        self.history.add_lesson_entry("Earlier", "• **Exhausted**")
        fallback = self.client._get_fallback_test()
        self.history.add_test_entry("Old", fallback["question"], fallback["answer"])
        self.ai.side_effect = [None, LESSON, None, FRESH]
        await self.bot.send_lesson()
        await self.bot.send_test()
        self.assertEqual(self.telegram.await_count, 2)
        self.assertEqual(self.history.history[-1]["topic"], "🌧 Weather & travel")
        self.assertEqual(self.history.tests_history[-1]["answer"], "since")

    async def test_incomplete_ai_responses_use_checked_fallbacks(self):
        self.ai.side_effect = ["Invalid lesson", "QUESTION: A partial quiz ...."]
        await self.bot.send_lesson()
        await self.bot.send_test()
        self.assertEqual(self.telegram.await_count, 2)
        self.assertIn("exhausted", self.history.taught_items_meta)
        self.assertEqual(self.history.tests_history[0]["answer"], "meeting")
        self.assertTrue(self.bot.current_test["is_fallback"])

    async def test_telegram_failure_keeps_previous_state(self):
        self.telegram.return_value = FAIL
        self.bot.current_test = previous = {"question": "Previous"}
        self.bot.test_message_id = 42
        for response in (LESSON, None):
            self.ai.return_value = response
            await self.bot.send_lesson()
        for mode in ("inline", "poll"):
            for response in (QUIZ, None):
                self.ai.return_value = response
                await self.bot.send_test(mode)
        self.assertEqual(self.telegram.await_count, 6)
        self.assertIs(self.bot.current_test, previous)
        self.assertEqual(self.bot.test_message_id, 42)
        self.assertFalse(self.bot.active_tests)
        self.assertEqual((self.bot.post_count, self.bot.test_count), (0, 0))
        saved = topic_history.TopicHistory(self.path)
        self.assertFalse(saved.history or saved.tests_history or saved.taught_items_meta)

    async def check_batch(self, mode):
        self.seed_quiz()
        old = self.client._parse_test(QUIZ)
        fresh = self.client._parse_test(FRESH)
        self.ai.return_value = json.dumps([old, fresh, fresh, None, {}, self.client._get_fallback_test()])
        with patch("asyncio.sleep", new_callable=AsyncMock):
            await self.bot.generate_and_send_batch_tests("Grammar", mode)
        self.assertEqual(self.telegram.await_count, 2)
        self.assertEqual([r["answer"] for r in self.history.tests_history], ["on", "since", "meeting"])
        self.assertEqual(self.history.tests_history[-1]["topic"], "Grammar")
        self.assertEqual(self.bot.test_count, 2)
        self.assertIsNone(self.bot.current_test)
        self.assertEqual(len(self.bot.active_tests), 2 if mode == "inline" else 0)

    async def test_batch_poll(self):
        await self.check_batch("poll")

    async def test_batch_inline(self):
        await self.check_batch("inline")

    async def test_batch_failure_does_not_create_phantom_vote_or_memory(self):
        self.ai.return_value = json.dumps([self.client._parse_test(QUIZ), self.client._parse_test(FRESH)])
        self.telegram.side_effect = [FAIL, OK]
        with patch("asyncio.sleep", new_callable=AsyncMock):
            await self.bot.generate_and_send_batch_tests("Grammar")
        self.assertEqual([r["answer"] for r in self.history.tests_history], ["since"])
        self.assertEqual((self.bot.test_count, len(self.bot.active_tests)), (1, 1))

    async def test_dec31_lesson_html(self):
        self.ai.return_value = LESSON
        await self.bot.send_lesson()
        method, data = self.telegram.await_args.args
        self.assertEqual((method, data["parse_mode"]), ("sendMessage", "HTML"))
        self.assertEqual(digest(data["text"]), "9777dbbd407a835323928adb8bdfc39125d46c7318b7706b9db3ddee999ba559")
        self.assertEqual(data["text"].count("• "), 3)
        for clutter in ("Discard", "Core Teachings", "Your Turn", "#Weather"):
            self.assertNotIn(clutter, data["text"])

    async def test_dec31_inline_html_and_voting_buttons(self):
        self.ai.return_value = QUIZ
        await self.bot.send_test("inline")
        method, data = self.telegram.await_args.args
        self.assertEqual((method, data["parse_mode"]), ("sendMessage", "HTML"))
        self.assertEqual(digest(data["text"]), "100f34bfa73287748a8122a0d9273635fd24271e5081e95360f69f57379d4eb3")
        rows = data["reply_markup"]["inline_keyboard"]
        self.assertEqual(list(map(len, rows)), [2, 1])
        (test_id, state), = self.bot.active_tests.items()
        self.assertEqual(state["options"][state["correct_idx"]], "on")
        for i, button in enumerate(rows[0] + rows[1]):
            self.assertEqual(button, {"text": state["options"][i], "callback_data": f"testvote_{test_id}_{i}"})

    async def test_telegram_html_retry_records_once(self):
        self.ai.return_value = LESSON
        self.telegram.side_effect = [{"ok": False, "error": "HTTP 400"}, OK]
        await self.bot.send_lesson()
        self.assertEqual(self.telegram.await_count, 2)
        self.assertNotIn("parse_mode", self.telegram.await_args.args[1])
        self.assertEqual((self.bot.post_count, len(self.history.history)), (1, 1))

    async def delayed_ok(self, *args, **kwargs):
        await asyncio.sleep(0.01)
        return OK

    async def test_concurrent_lessons(self):
        self.ai.return_value = LESSON
        self.telegram.side_effect = self.delayed_ok
        await asyncio.gather(self.bot.send_lesson(), self.bot.send_lesson())
        self.telegram.assert_awaited_once()
        self.assertEqual(len(self.history.history), 1)

    async def test_concurrent_quizzes(self):
        self.ai.return_value = QUIZ
        self.telegram.side_effect = self.delayed_ok
        await asyncio.gather(self.bot.send_test("inline"), self.bot.send_test("poll"))
        self.telegram.assert_awaited_once()
        self.assertEqual(len(self.history.tests_history), 1)

    async def test_near_duplicate_quiz_is_blocked(self):
        self.seed_quiz()
        self.ai.return_value = QUIZ.replace("engineer", "technician")
        await self.bot.send_test()
        self.assertEqual(self.ai.call_count, 3)
        self.telegram.assert_not_awaited()
        self.assertEqual(len(self.history.tests_history), 1)

    async def test_concurrent_batch_and_single_quiz(self):
        question = self.client._parse_test(QUIZ)
        self.ai.return_value = QUIZ
        self.telegram.side_effect = self.delayed_ok
        # Skip pacing between questions but allow the mock Telegram request to yield.
        real_sleep = asyncio.sleep

        async def no_pacing(delay):
            await real_sleep(0 if delay == 6 else delay)

        with patch.object(self.client, "generate_batch_tests", return_value=[question]), \
             patch("asyncio.sleep", new=no_pacing):
            await asyncio.gather(self.bot.generate_and_send_batch_tests("Grammar"),
                                 self.bot.send_test("poll"))
        self.telegram.assert_awaited_once()
        self.assertEqual((self.bot.test_count, len(self.history.tests_history)), (1, 1))

    async def test_rejected_fallback_after_duplicate_does_not_leak(self):
        self.seed_quiz()
        self.seed_lesson()
        self.history.add_lesson_entry("Earlier", "• **Exhausted**")
        fallback = self.client._get_fallback_test()
        self.history.add_test_entry("Old", fallback["question"], fallback["answer"])
        self.ai.side_effect = [LESSON, LESSON, None, QUIZ, QUIZ, None]
        await self.bot.send_lesson()
        await self.bot.send_test("inline")
        self.telegram.assert_not_awaited()
        self.assertEqual((self.bot.post_count, self.bot.test_count), (0, 0))
        self.assertEqual((len(self.history.history), len(self.history.tests_history)), (2, 2))
