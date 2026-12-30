"""
Topic History & Memory Manager v2 — Multi-Tiered Anti-Repetition Engine
Features:
- Normalized & stem-aware vocabulary/idiom/rule tracking with timestamps & categories
- Post-generation lesson & quiz duplication detection (term overlap + Jaccard keyword similarity)
- Category-prioritized forbidden blacklists & rotating pedagogical angles
- Persisted curriculum rotation state across server restarts
- Automated tiered memory cleaner (14d topic cooldown / 45d test history / 90d vocab expiry)
"""

import json
import os
import re
import sys
import io
from datetime import datetime, timedelta

# Fix Windows console encoding for Unicode/emojis
if sys.platform == 'win32':
    if hasattr(sys.stdout, 'buffer') and not getattr(sys.stdout, '_is_utf8_wrapped', False):
        try:
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
            sys.stdout._is_utf8_wrapped = True
        except Exception:
            pass

from config import (
    TOPIC_HISTORY_FILE,
    RECENT_TOPICS_COOLDOWN,
    MEMORY_BLACKLIST_LIMIT,
    MEMORY_HISTORY_SUMMARY_LIMIT,
    LESSON_SIMILARITY_THRESHOLD,
    TEST_SIMILARITY_THRESHOLD,
    TOPIC_COOLDOWN_TTL_DAYS,
    TEST_MEMORY_TTL_DAYS,
    VOCAB_MEMORY_TTL_DAYS,
    ARCHIVE_MAX_LESSONS,
)

# Common English stopwords excluded from content similarity fingerprints
STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "you", "your", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "will", "just", "from", "they", "them",
    "their", "what", "when", "where", "which", "who", "how", "why", "all", "any",
    "one", "two", "three", "more", "most", "very", "too", "also", "into", "out",
    "about", "than", "then", "there", "here", "been", "being", "does", "did", "doing",
    "would", "could", "should", "might", "must", "she", "her", "his", "him", "its",
    "our", "use", "used", "using", "say", "said", "instead", "don", "dont", "lesson",
    "english", "native", "speakers", "word", "words", "phrase", "phrases", "sentence",
    "example", "tip", "pro", "hack", "memory", "hook", "core", "teachings", "turn",
    "distinct", "below", "write", "comment", "comments", "meaning", "means", "like",
    "make", "makes", "made", "very", "really", "actually", "often", "always", "never",
}

PEDAGOGICAL_ANGLES = [
    "Focus on modern everyday spoken English and natural native conversations.",
    "Focus on workplace, career, and polished professional communication.",
    "Focus on expressive storytelling, nuance, and C1-level precision.",
    "Focus on subtle traps intermediate learners fall into and how to fix them.",
    "Focus on lively social situations, reactions, and idiomatic flair.",
    "Focus on contrasting formal vs. casual usage in real-world contexts.",
]

ITEM_CATEGORIES = [
    "vocabulary",
    "phrasal_verbs",
    "idioms",
    "grammar_rules",
    "collocations",
    "mistakes",
]


def _normalize_term(term: str) -> str:
    """Normalize a word/phrase for case- and punctuation-insensitive matching."""
    if not term:
        return ""
    s = term.lower().strip()
    s = re.sub(r"[^\w\s'-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    # Remove leading articles for comparison
    for prefix in ("to ", "a ", "an ", "the "):
        if s.startswith(prefix) and len(s) > len(prefix) + 2:
            s = s[len(prefix):]
            break
    return s


def _light_stem(word: str) -> str:
    """Lightweight English stemmer to catch inflectional duplicates (e.g. bounce/bouncing/bounced)."""
    w = word.lower().strip("'-")
    if len(w) <= 4:
        return w
    for suffix in ("ingly", "edly", "iness", "ment", "ness", "tion", "sion", "able", "ible", "ing", "ied", "ies", "ed", "es", "ly", "s"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            stem = w[:-len(suffix)]
            if suffix in ("ing", "ed") and len(stem) >= 3 and stem[-1] == stem[-2]:
                stem = stem[:-1]
            if stem.endswith("e") and len(stem) >= 4:
                stem = stem[:-1]
            return stem
    if w.endswith("e") and len(w) >= 4:
        return w[:-1]
    return w


def _term_stem_key(term: str) -> str:
    """Build a stem signature for a word or multi-word phrase."""
    norm = _normalize_term(term)
    if not norm:
        return ""
    tokens = [t for t in re.split(r"[\s\-]+", norm) if t]
    return " ".join(_light_stem(t) for t in tokens)


def _extract_keywords(text: str, limit: int = 40) -> list[str]:
    """Extract significant stemmed keywords from text for Jaccard similarity."""
    if not text:
        return []
    cleaned = re.sub(r"https?://\S+", " ", text.lower())
    tokens = re.findall(r"[a-z]{3,}", cleaned)
    keywords = []
    seen = set()
    for tok in tokens:
        if tok in STOPWORDS:
            continue
        stem = _light_stem(tok)
        if stem not in STOPWORDS and stem not in seen:
            seen.add(stem)
            keywords.append(stem)
        if len(keywords) >= limit:
            break
    return keywords


def _jaccard_similarity(set_a: set, set_b: set) -> float:
    if not set_a or not set_b:
        return 0.0
    union = set_a | set_b
    return len(set_a & set_b) / len(union) if union else 0.0


def _parse_iso(ts: str) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts)
    except Exception:
        return None


class TopicHistory:
    """
    Multi-Tier Memory Architecture (v2):
    1. Cooldown Memory: Sliding window + 14-day TTL for curriculum topics.
    2. Timestamped Concept & Vocab Registers: Deduplicated, stem-indexed taught items
       tagged with both linguistic category and lesson category (90-day active window).
    3. Lesson Archive with Keyword Fingerprints: Detects content overlap even with new titles.
    4. Test Archive: Tracks questions & answers (45-day active window) to block quiz repeats.
    5. Persisted Rotation & Auto-Cleaner State: Survives server restarts seamlessly.
    """

    def __init__(self, history_file: str = None):
        self.history_file = history_file or TOPIC_HISTORY_FILE
        self.cooldown_window = RECENT_TOPICS_COOLDOWN
        self.blacklist_limit = MEMORY_BLACKLIST_LIMIT
        self.summary_limit = MEMORY_HISTORY_SUMMARY_LIMIT

        # Core memory containers
        self.topics = []
        self.recent_topics = []          # List of topic strings (backward-compatible)
        self.recent_topics_meta = []     # List of {"topic": str, "timestamp": iso}
        self.taught_items = {cat: [] for cat in ITEM_CATEGORIES}
        self.taught_items_meta = {}      # norm_key -> {term, stem, category, lesson_category, first_seen, last_seen, count}
        self.history = []                # Lesson archive records (with keyword fingerprints)
        self.tests_history = []          # Quiz records
        self.category_idx = 0            # Persisted category rotation index
        self.angle_idx = 0               # Persisted pedagogical angle index
        self.last_cleanup_at = None
        self.cleanup_count = 0
        self.last_cleanup_report = {}
        self.stats = {
            "total_lessons": 0,
            "total_tests": 0,
            "unique_items_taught": 0,
        }

        self._load_history()

    def _load_history(self):
        """Load and seamlessly migrate v1 or v2 history from disk."""
        if not os.path.exists(self.history_file):
            self._save_history()
            return

        try:
            with open(self.history_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            self.topics = data.get("topics", [])
            self.recent_topics = data.get("recent_topics", self.topics[-self.cooldown_window:])
            self.recent_topics_meta = data.get("recent_topics_meta", [])
            self.history = data.get("history", [])
            self.tests_history = data.get("tests_history", [])
            self.category_idx = int(data.get("category_idx", 0))
            self.angle_idx = int(data.get("angle_idx", 0))
            self.last_cleanup_at = data.get("last_cleanup_at")
            self.cleanup_count = int(data.get("cleanup_count", 0))
            self.last_cleanup_report = data.get("last_cleanup_report", {})

            # Backfill recent_topics_meta if migrating from v1
            now_iso = datetime.now().isoformat()
            if not self.recent_topics_meta and self.recent_topics:
                self.recent_topics_meta = [
                    {"topic": t, "timestamp": now_iso} for t in self.recent_topics
                ]

            saved_items = data.get("taught_items", {})
            for cat in ITEM_CATEGORIES:
                self.taught_items[cat] = saved_items.get(cat, [])

            self.taught_items_meta = data.get("taught_items_meta", {})

            # Migrate v1 taught_items into taught_items_meta
            if not self.taught_items_meta:
                if any(self.taught_items.values()):
                    for cat, items in self.taught_items.items():
                        for item in items:
                            self._upsert_item_meta(item, item_category=cat, timestamp=now_iso)
                elif self.history:
                    self._migrate_legacy_items()

            # Backfill keyword fingerprints for older history entries
            for entry in self.history:
                if entry.get("type") == "lesson" and "keywords" not in entry:
                    text_src = f"{entry.get('topic', '')} {entry.get('summary', '')} {entry.get('content_snippet', '')}"
                    entry["keywords"] = _extract_keywords(text_src)

            self._sync_taught_items_lists()
            self.stats = data.get("stats", {
                "total_lessons": len([h for h in self.history if h.get("type") == "lesson"]),
                "total_tests": len(self.tests_history),
                "unique_items_taught": len(self.taught_items_meta),
            })

        except (json.JSONDecodeError, IOError) as e:
            print(f"Error loading topic history ({e}). Initializing clean memory.")
            self._save_history()

    def _migrate_legacy_items(self):
        """Extract taught items from legacy history entries to backfill memory registers."""
        for entry in self.history:
            if entry.get("type") == "lesson":
                ts = entry.get("timestamp", datetime.now().isoformat())
                lesson_cat = entry.get("category", "")
                items = entry.get("target_items") or self.extract_target_items(
                    entry.get("content_snippet", "") + " " + entry.get("summary", "")
                )
                self._register_target_items(items, lesson_category=lesson_cat, timestamp=ts)

    def _sync_taught_items_lists(self):
        """Rebuild categorized taught_items lists from taught_items_meta (ordered by last_seen)."""
        rebuilt = {cat: [] for cat in ITEM_CATEGORIES}
        sorted_meta = sorted(
            self.taught_items_meta.values(),
            key=lambda m: m.get("last_seen", "")
        )
        for meta in sorted_meta:
            cat = meta.get("category", "vocabulary")
            if cat not in rebuilt:
                cat = "vocabulary"
            rebuilt[cat].append(meta["term"])
        self.taught_items = rebuilt

    def _save_history(self):
        """Atomically persist memory state to disk."""
        try:
            self._sync_taught_items_lists()
            self.recent_topics = [m["topic"] for m in self.recent_topics_meta]

            self.stats["total_lessons"] = len([h for h in self.history if h.get("type") == "lesson"])
            self.stats["total_tests"] = len(self.tests_history)
            self.stats["unique_items_taught"] = len(self.taught_items_meta)

            data = {
                "schema_version": 2,
                "topics": self.topics,
                "recent_topics": self.recent_topics,
                "recent_topics_meta": self.recent_topics_meta,
                "taught_items": self.taught_items,
                "taught_items_meta": self.taught_items_meta,
                "history": self.history,
                "tests_history": self.tests_history,
                "category_idx": self.category_idx,
                "angle_idx": self.angle_idx,
                "last_cleanup_at": self.last_cleanup_at,
                "cleanup_count": self.cleanup_count,
                "last_cleanup_report": self.last_cleanup_report,
                "stats": self.stats,
                "count": len(self.topics),
                "history_count": len(self.history),
                "last_updated": datetime.now().isoformat(),
            }

            temp_file = f"{self.history_file}.tmp"
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            os.replace(temp_file, self.history_file)
        except IOError as e:
            print(f"Error saving topic history: {e}")

    def set_category_idx(self, idx: int):
        """Persist current category rotation index."""
        self.category_idx = idx
        self._save_history()

    def extract_target_items(self, text: str) -> list[str]:
        """Deep extraction of taught expressions, vocabulary, idioms, and rules."""
        if not text:
            return []

        extracted = []
        skip_terms = {
            "example", "pro tip", "rule", "tip", "note", "challenge", "mini quiz",
            "don't say", "instead say", "the hook", "hook", "your turn", "follow us",
            "3 distinct core teachings", "core teachings", "memory hack", "pro tip & memory hack",
        }

        # 1. Explicit TARGET_ITEMS: header
        target_line_match = re.search(r"TARGET_ITEMS:\s*(.*)", text, re.IGNORECASE)
        if target_line_match:
            for it in target_line_match.group(1).split(","):
                clean = it.strip().strip("'\"-•*")
                if clean and len(clean) > 1 and _normalize_term(clean) not in [_normalize_term(e) for e in extracted]:
                    extracted.append(clean)

        # 2. Markdown bold terms: **term**
        for term in re.findall(r"\*\*(.+?)\*\*", text):
            term_clean = term.strip().strip(":#-• ")
            low = term_clean.lower()
            if (
                term_clean
                and len(term_clean.split()) <= 5
                and low not in skip_terms
                and not any(s in low for s in ("don't say", "instead say", "pro tip", "the hook", "your turn", "core teaching"))
            ):
                if _normalize_term(term_clean) not in [_normalize_term(e) for e in extracted]:
                    extracted.append(term_clean)

        # 3. HTML bold tags: <b>term</b>
        for term in re.findall(r"<b>(.+?)</b>", text, re.IGNORECASE):
            term_clean = term.strip().strip(":#-• ")
            low = term_clean.lower()
            if (
                term_clean
                and len(term_clean.split()) <= 5
                and low not in skip_terms
                and not any(s in low for s in ("don't say", "instead say", "pro tip", "the hook", "your turn", "follow us"))
            ):
                if _normalize_term(term_clean) not in [_normalize_term(e) for e in extracted]:
                    extracted.append(term_clean)

        return extracted[:10]

    def _categorize_item(self, item: str) -> str:
        """Classify a taught expression into an appropriate linguistic register."""
        lower = item.lower()
        words = lower.split()

        particles = {"up", "down", "out", "in", "off", "on", "away", "back", "over", "into", "through", "across", "for", "with"}
        if len(words) in (2, 3) and any(p in words[1:] for p in particles):
            return "phrasal_verbs"

        if " vs " in f" {lower} " or "/" in lower:
            return "mistakes"

        if any(g in lower for g in ("conditional", "perfect", "past", "present", "modal", "inversion", "passive", "gerund", "infinitive", "clause", "subjunctive")):
            return "grammar_rules"

        if len(words) >= 3:
            return "idioms"

        if len(words) == 2:
            return "collocations"

        return "vocabulary"

    def _upsert_item_meta(
        self,
        item: str,
        item_category: str = None,
        lesson_category: str = "",
        timestamp: str = None,
    ):
        clean = item.strip().strip("\"'")
        norm = _normalize_term(clean)
        if not norm or len(norm) < 2:
            return

        now_iso = timestamp or datetime.now().isoformat()
        cat = item_category or self._categorize_item(clean)
        stem = _term_stem_key(clean)

        if norm in self.taught_items_meta:
            meta = self.taught_items_meta[norm]
            meta["last_seen"] = now_iso
            meta["count"] = int(meta.get("count", 1)) + 1
            if lesson_category and not meta.get("lesson_category"):
                meta["lesson_category"] = lesson_category
        else:
            self.taught_items_meta[norm] = {
                "term": clean,
                "norm": norm,
                "stem": stem,
                "category": cat,
                "lesson_category": lesson_category,
                "first_seen": now_iso,
                "last_seen": now_iso,
                "count": 1,
            }

    def _register_target_items(self, items: list[str], lesson_category: str = "", timestamp: str = None):
        for item in items:
            self._upsert_item_meta(item, lesson_category=lesson_category, timestamp=timestamp)

    def _extract_summary(self, content: str) -> str:
        """Extract key examples, vocabulary, or rules from lesson text."""
        if not content:
            return ""

        italics = re.findall(r"_(.*?)_", content)
        important_lines = []
        for line in content.split("\n"):
            line_str = line.strip()
            if any(line_str.startswith(icon) for icon in ("✍️", "✅", "🎯", "💡", "📝", "⭐", "🔥", "📚", "•", "1.", "2.", "3.")):
                cleaned = line_str.replace("_", "").replace("*", "").strip()
                if cleaned and len(cleaned) < 120:
                    important_lines.append(cleaned)

        parts = []
        if italics:
            parts.append("Examples: " + ", ".join(f"'{it.strip()}'" for it in italics[:3]))
        if important_lines:
            parts.append("Highlights: " + " | ".join(important_lines[:3]))

        if parts:
            return " ".join(parts)

        return content.replace("\n", " ").strip()[:140]

    # ------------------------------------------------------------------
    # Post-Generation Duplication & Overlap Detection
    # ------------------------------------------------------------------

    def check_lesson_duplication(self, lesson_data: dict) -> tuple[bool, list[str], str]:
        """
        Inspect a newly generated lesson before posting to catch:
        1. Any target item / bold taught term already in active memory (exact or stemmed match).
        2. High keyword Jaccard similarity against recent lessons.
        Returns: (is_duplicate, overlapping_terms, reason)
        """
        if not lesson_data:
            return False, [], ""

        # Build lookup sets from active memory
        known_norms = set(self.taught_items_meta.keys())
        known_stems = {
            m.get("stem"): m.get("term")
            for m in self.taught_items_meta.values()
            if m.get("stem")
        }

        candidate_items = list(lesson_data.get("target_items") or [])
        body = lesson_data.get("content", "")
        for extracted in self.extract_target_items(body):
            if _normalize_term(extracted) not in [_normalize_term(c) for c in candidate_items]:
                candidate_items.append(extracted)

        overlapping = []
        for item in candidate_items:
            norm = _normalize_term(item)
            stem = _term_stem_key(item)
            if not norm or len(norm) < 2:
                continue
            if norm in known_norms:
                overlapping.append(self.taught_items_meta[norm]["term"])
            elif stem and stem in known_stems:
                overlapping.append(f"{item} (similar to '{known_stems[stem]}')")

        if overlapping:
            return (
                True,
                overlapping,
                f"Overlapping taught items detected: {', '.join(overlapping[:5])}",
            )

        # Check keyword similarity against last 50 lessons
        new_kw = set(_extract_keywords(f"{lesson_data.get('topic', '')} {body}"))
        if len(new_kw) >= 8:
            recent_lessons = [h for h in self.history if h.get("type") == "lesson"][-50:]
            for prev in recent_lessons:
                prev_kw = set(prev.get("keywords") or _extract_keywords(
                    f"{prev.get('topic', '')} {prev.get('summary', '')} {prev.get('content_snippet', '')}"
                ))
                sim = _jaccard_similarity(new_kw, prev_kw)
                if sim >= LESSON_SIMILARITY_THRESHOLD:
                    return (
                        True,
                        prev.get("target_items", []),
                        f"Content too similar ({sim:.0%}) to previous lesson '{prev.get('topic', '')}'",
                    )

        return False, [], ""

    def check_test_duplication(self, test_data: dict) -> tuple[bool, str]:
        """Detect duplicate or near-duplicate quiz questions before posting."""
        if not test_data:
            return False, ""

        new_q = test_data.get("question", "").strip()
        new_a = _normalize_term(test_data.get("answer", ""))
        new_q_norm = _normalize_term(new_q)
        new_kw = set(_extract_keywords(new_q))

        for prev in self.tests_history[-80:]:
            prev_q = prev.get("question", "").strip()
            prev_a = _normalize_term(prev.get("answer", ""))
            prev_q_norm = _normalize_term(prev_q)

            if new_q_norm and new_q_norm == prev_q_norm:
                return True, f"Exact duplicate question: '{prev_q[:60]}'"

            prev_kw = set(_extract_keywords(prev_q))
            sim = _jaccard_similarity(new_kw, prev_kw)
            if sim >= TEST_SIMILARITY_THRESHOLD or (new_a and new_a == prev_a and sim >= 0.35):
                return True, f"Near-duplicate quiz ({sim:.0%}, answer '{prev_a}'): '{prev_q[:60]}'"

        return False, ""

    # ------------------------------------------------------------------
    # Recording Entries
    # ------------------------------------------------------------------

    def add_lesson_entry(
        self,
        topic: str,
        content: str,
        category: str = "",
        target_items: list[str] = None,
        summary: str = None,
        curriculum_topic: str = "",
    ):
        """Record a lesson, register taught items with metadata, and save keyword fingerprint."""
        normalized = topic.strip()
        cooldown_key = (curriculum_topic or normalized).strip()
        now_iso = datetime.now().isoformat()

        if cooldown_key.lower() not in [t.lower() for t in self.topics]:
            self.topics.append(cooldown_key)

        # Update sliding cooldown queue with timestamp
        self.recent_topics_meta.append({"topic": cooldown_key, "timestamp": now_iso})
        if len(self.recent_topics_meta) > self.cooldown_window:
            self.recent_topics_meta = self.recent_topics_meta[-self.cooldown_window:]

        items = target_items or self.extract_target_items(content)
        self._register_target_items(items, lesson_category=category, timestamp=now_iso)

        extracted_summary = summary or self._extract_summary(content)
        keywords = _extract_keywords(f"{normalized} {content}")

        entry = {
            "topic": normalized,
            "curriculum_topic": cooldown_key,
            "category": category,
            "type": "lesson",
            "timestamp": now_iso,
            "target_items": items,
            "summary": extracted_summary,
            "keywords": keywords,
            "content_snippet": content[:300] if content else "",
        }
        self.history.append(entry)
        self.angle_idx = (self.angle_idx + 1) % len(PEDAGOGICAL_ANGLES)
        self._save_history()

        print(
            f"[MEMORY] Recorded lesson: \"{normalized}\" | Taught Items: {items} "
            f"(Archive: {len(self.history)}, Unique Active Items: {len(self.taught_items_meta)})"
        )

    def add_test_entry(self, topic_or_name: str, question: str, answer: str, category: str = ""):
        """Add test record to prevent quiz duplicates."""
        normalized = topic_or_name.strip()
        now_iso = datetime.now().isoformat()

        entry = {
            "topic": normalized,
            "category": category,
            "type": "test",
            "timestamp": now_iso,
            "question": question,
            "answer": answer,
        }
        self.tests_history.append(entry)
        self._save_history()
        print(f"[MEMORY] Recorded test: \"{question[:45]}...\" (Answer: {answer})")

    # ------------------------------------------------------------------
    # Prompt Memory Context Builders
    # ------------------------------------------------------------------

    def get_lesson_memory_context(
        self,
        category: str = "",
        topic: str = "",
        extra_forbidden: list[str] = None,
    ) -> str:
        """
        Builds a category-aware anti-repetition prompt block:
        1. Priority 1: Extra forbidden items (from retry rejections) + ALL items from same category.
        2. Priority 2: Most recent global taught items up to MEMORY_BLACKLIST_LIMIT.
        3. Recent lesson summaries (prioritizing same category + latest lessons).
        4. Rotating pedagogical angle directive.
        """
        blacklist = []
        seen = set()

        def _push(term: str):
            norm = _normalize_term(term)
            if norm and norm not in seen and len(blacklist) < self.blacklist_limit:
                seen.add(norm)
                blacklist.append(term.strip())

        # Priority 0: Immediate retry rejections
        if extra_forbidden:
            for item in extra_forbidden:
                _push(item)

        # Priority 1: All items previously taught in the SAME lesson category
        sorted_meta = sorted(
            self.taught_items_meta.values(),
            key=lambda m: m.get("last_seen", ""),
            reverse=True,
        )
        if category:
            for m in sorted_meta:
                if m.get("lesson_category", "").lower() == category.lower():
                    _push(m["term"])

        # Priority 2: Most recently taught items across ALL categories
        for m in sorted_meta:
            _push(m["term"])

        blacklist_str = ", ".join(f'"{item}"' for item in blacklist)

        # Gather recent lessons: same category first, then latest overall
        all_lessons = [h for h in self.history if h.get("type") == "lesson"]
        same_cat_lessons = [
            h for h in all_lessons
            if category and h.get("category", "").lower() == category.lower()
        ][-12:]
        latest_lessons = all_lessons[-self.summary_limit:]

        combined = []
        seen_ts = set()
        for item in same_cat_lessons + latest_lessons:
            key = (item.get("timestamp", ""), item.get("topic", ""))
            if key not in seen_ts:
                seen_ts.add(key)
                combined.append(item)
        combined = combined[-self.summary_limit:]

        summary_lines = []
        for item in combined:
            t = item.get("topic", "General")
            items = item.get("target_items", [])
            items_str = f" [Taught: {', '.join(items)}]" if items else ""
            summary_lines.append(f'• "{t}"{items_str}')

        summaries_block = "\n".join(summary_lines) if summary_lines else "No previous lessons yet."
        angle_directive = PEDAGOGICAL_ANGLES[self.angle_idx % len(PEDAGOGICAL_ANGLES)]

        return f"""=== STRICT MEMORY & ANTI-REPETITION CONTEXT ===
1. FORBIDDEN WORDS / IDIOMS / PHRASAL VERBS / RULES (ALREADY TAUGHT — DO NOT TEACH, DEFINE, OR REUSE ANY OF THESE OR THEIR INFLECTIONS):
[{blacklist_str if blacklist_str else "None yet"}]

2. PREVIOUS LESSONS ALREADY POSTED IN THIS CHANNEL:
{summaries_block}

3. FRESH TEACHING ANGLE FOR THIS POST:
{angle_directive}

CRITICAL RULES:
- Every single one of your 3 target items MUST be 100% NEW and NOT in the forbidden list above (not even a different tense/form of a forbidden word!).
- Do NOT repeat concepts, examples, or titles from the previous lessons above."""

    def get_test_memory_context(self, extra_forbidden: list[str] = None) -> str:
        """Builds memory context for quiz generation to avoid duplicate questions."""
        recent_tests = self.tests_history[-30:]
        test_lines = []
        for t in recent_tests:
            q = t.get("question", "")
            a = t.get("answer", "")
            test_lines.append(f'• "{q}" -> Answer: "{a}"')

        extra_block = ""
        if extra_forbidden:
            extra_block = "\nREJECTED DUPLICATES (DO NOT REPEAT): " + "; ".join(extra_forbidden)

        tests_block = "\n".join(test_lines) if test_lines else "No previous tests yet."

        return f"""=== PREVIOUS TESTS MEMORY (DO NOT REPEAT) ===
Already tested questions & answers:
{tests_block}{extra_block}

CRITICAL: Create a completely NEW sentence testing a DIFFERENT grammar rule, phrasal verb, collocation, or preposition than any listed above."""

    # ------------------------------------------------------------------
    # Auto Memory Cleaner (Tiered TTL Hygiene)
    # ------------------------------------------------------------------

    def run_auto_cleanup(self, force: bool = False) -> dict:
        """
        Tiered Auto Memory Cleaner:
        - Tier 1 (14 days): Expires old curriculum topics from cooldown so broad topics can cycle naturally.
        - Tier 2 (45 days): Prunes old quiz records from tests_history (keeping recent 25 minimum).
        - Tier 3 (90 days): Expires old taught vocabulary/idioms so after 3 months concepts can be revisited fresh.
        - Tier 4 (Compaction): Caps lesson archive at ARCHIVE_MAX_LESSONS records.
        """
        now = datetime.now()
        topic_cutoff = now - timedelta(days=TOPIC_COOLDOWN_TTL_DAYS)
        test_cutoff = now - timedelta(days=TEST_MEMORY_TTL_DAYS)
        vocab_cutoff = now - timedelta(days=VOCAB_MEMORY_TTL_DAYS)

        # Tier 1: Topic Cooldown Decay
        before_topics = len(self.recent_topics_meta)
        kept_topics = []
        for entry in self.recent_topics_meta:
            dt = _parse_iso(entry.get("timestamp", ""))
            if dt is None or dt >= topic_cutoff:
                kept_topics.append(entry)
        topics_pruned = before_topics - len(kept_topics)
        self.recent_topics_meta = kept_topics

        # Tier 2: Test History Decay (keep at least last 25 unless older than 2x TTL)
        before_tests = len(self.tests_history)
        hard_test_cutoff = now - timedelta(days=TEST_MEMORY_TTL_DAYS * 2)
        recent_tail = self.tests_history[-25:] if len(self.tests_history) > 25 else list(self.tests_history)
        older_head = self.tests_history[:-25] if len(self.tests_history) > 25 else []

        kept_tests = []
        for entry in older_head:
            dt = _parse_iso(entry.get("timestamp", ""))
            if dt is None or dt >= test_cutoff:
                kept_tests.append(entry)
        for entry in recent_tail:
            dt = _parse_iso(entry.get("timestamp", ""))
            if dt is None or dt >= hard_test_cutoff:
                kept_tests.append(entry)
        tests_pruned = before_tests - len(kept_tests)
        self.tests_history = kept_tests

        # Tier 3: Taught Items 90-day Rolling Expiry
        before_items = len(self.taught_items_meta)
        expired_keys = []
        for norm_key, meta in self.taught_items_meta.items():
            dt = _parse_iso(meta.get("last_seen", ""))
            if dt is not None and dt < vocab_cutoff:
                expired_keys.append(norm_key)
        for k in expired_keys:
            del self.taught_items_meta[k]
        items_expired = before_items - len(self.taught_items_meta)

        # Tier 4: Archive Compaction
        before_archive = len(self.history)
        if len(self.history) > ARCHIVE_MAX_LESSONS:
            self.history = self.history[-ARCHIVE_MAX_LESSONS:]
        archive_compacted = before_archive - len(self.history)

        report = {
            "timestamp": now.isoformat(),
            "topics_pruned": topics_pruned,
            "tests_pruned": tests_pruned,
            "items_expired": items_expired,
            "archive_compacted": archive_compacted,
            "total_cleaned": topics_pruned + tests_pruned + items_expired + archive_compacted,
        }

        self.last_cleanup_at = now.isoformat()
        self.cleanup_count += 1
        self.last_cleanup_report = report
        self._save_history()

        print(
            f"[MEMORY-CLEANER] Auto-cleanup #{self.cleanup_count} complete: "
            f"topics={topics_pruned}, tests={tests_pruned}, items={items_expired}, archive={archive_compacted}"
        )
        return report

    # ------------------------------------------------------------------
    # Query & Reset Helpers
    # ------------------------------------------------------------------

    def is_topic_recent(self, topic: str) -> bool:
        norm = topic.strip().lower()
        return norm in [m["topic"].lower() for m in self.recent_topics_meta]

    def get_used_topics(self) -> list[str]:
        return self.topics.copy()

    def get_recent_topics(self) -> list[str]:
        return [m["topic"] for m in self.recent_topics_meta]

    def reset_cooldown(self):
        """Soft reset: clears topic cooldown buffer while preserving taught vocabulary & history."""
        self.recent_topics_meta = []
        self.recent_topics = []
        self._save_history()
        print("[MEMORY] Topic cooldown buffer reset. Taught vocabulary & idioms preserved.")

    def clear_tests_memory(self) -> int:
        """Clear only quiz/test history."""
        count = len(self.tests_history)
        self.tests_history = []
        self._save_history()
        print(f"[MEMORY] Cleared {count} test records.")
        return count

    def reset_history(self, full_wipe: bool = False):
        """Reset memory. If full_wipe=True, clears all registers, archive, and cooldowns."""
        if full_wipe:
            self.topics = []
            self.recent_topics = []
            self.recent_topics_meta = []
            self.history = []
            self.tests_history = []
            self.taught_items_meta = {}
            self.taught_items = {cat: [] for cat in ITEM_CATEGORIES}
            self.category_idx = 0
            self.angle_idx = 0
            self.stats = {
                "total_lessons": 0,
                "total_tests": 0,
                "unique_items_taught": 0,
            }
            self._save_history()
            print("[MEMORY] Full memory wipe executed.")
        else:
            self.reset_cooldown()

    def get_stats(self) -> dict:
        """Return comprehensive memory and auto-cleaner statistics."""
        self._sync_taught_items_lists()
        return {
            "total_lessons": len([h for h in self.history if h.get("type") == "lesson"]),
            "total_tests": len(self.tests_history),
            "topics_in_cooldown": len(self.recent_topics_meta),
            "total_topics_ever": len(self.topics),
            "cooldown_limit": self.cooldown_window,
            "unique_items_taught": len(self.taught_items_meta),
            "vocabulary_count": len(self.taught_items["vocabulary"]),
            "phrasal_verbs_count": len(self.taught_items["phrasal_verbs"]),
            "idioms_count": len(self.taught_items["idioms"]),
            "grammar_rules_count": len(self.taught_items["grammar_rules"]),
            "collocations_count": len(self.taught_items["collocations"]),
            "mistakes_count": len(self.taught_items["mistakes"]),
            "category_idx": self.category_idx,
            "last_cleanup_at": self.last_cleanup_at,
            "cleanup_count": self.cleanup_count,
            "last_cleanup_report": self.last_cleanup_report,
            "topic_ttl_days": TOPIC_COOLDOWN_TTL_DAYS,
            "test_ttl_days": TEST_MEMORY_TTL_DAYS,
            "vocab_ttl_days": VOCAB_MEMORY_TTL_DAYS,
        }
