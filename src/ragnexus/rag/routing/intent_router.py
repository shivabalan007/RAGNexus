from __future__ import annotations

import re
from ragnexus.llm.providers.base import ChatModel


class IntentRouter:
    """Low-cost three-way conversational intent router.

    The router distinguishes requests to recall this conversation from requests
    about a topic. Explicit general and memory signals are handled locally so
    routine turns do not incur an additional LLM round trip. Knowledge is the
    safe default; knowledge follow-ups still receive conversation history in
    the normal RAG pipeline.

    Memory detection is deliberately anchored on first/second-person markers
    ("I", "we", "my", "our", "you") so that ordinary topic questions such as
    "what is the first step of ingestion?" are never treated as recall.
    """

    MEMORY = "memory"
    KNOWLEDGE = "knowledge"
    GENERAL = "general"

    # Targets understood by ``recall_target``.
    RECALL_FIRST = "first"
    RECALL_PREVIOUS = "previous"

    _GENERAL_EXACT = {
        "hi", "hello", "hey", "good morning", "good afternoon", "good evening",
        "good night", "bye", "goodbye", "thanks", "thank you", "thank you so much",
        "nice to meet you", "how are you", "how are you?", "who are you",
        "who are you?", "tell me a joke", "good to see you",
    }

    _ORDINAL = r"(?:first|1st|initial|earliest|very first|last|latest|previous|prior|earlier|most recent)"
    _NOUN = r"(?:question|message|query|prompt|thing|topic|request|one)"

    _MEMORY_PATTERNS = (
        re.compile(r"\bwhat did (?:i|we|you) (?:ask|asked|say|said|tell|told|discuss|discussed|decide|decided|agree|agreed|mention|mentioned|recommend|type|typed|talk)\b"),
        re.compile(r"\bwhat have (?:i|we) (?:said|told|shared|mentioned|asked|discussed|talked)\b"),
        re.compile(r"\bwhat (?:was|were|is|are) (?:my|our|your) " + _ORDINAL + r"\b"),
        re.compile(r"\bwhat (?:was|were) (?:i|we) (?:asking|saying|talking|discussing)\b"),
        re.compile(r"\bwhat (?:are|were) we (?:talking|discussing|chatting)\b"),
        re.compile(r"\b(?:which|what) (?:question|message|thing|topic)s? (?:did|have|was|were) (?:i|we)\b"),
        re.compile(r"\b(?:did|have) (?:i|we) (?:ask|asked|say|said|mention|mentioned|tell|told|discuss|discussed|talk|talked)\b"),
        re.compile(r"\b(?:my|our|your) " + _ORDINAL + r" " + _NOUN + r"\b"),
        re.compile(r"\bthe " + _ORDINAL + r" (?:thing|question|message|prompt|query) (?:i|we) (?:asked|said|sent|typed|wrote)\b"),
        re.compile(r"\bwhat is my (?:name|goal|goals|preference|preferred|project|role)\b"),
        re.compile(r"\bremind me (?:what|about)\b"),
        re.compile(r"\b(?:summar(?:ize|ise)|recap) (?:of )?(?:our|this|the) (?:conversation|chat|discussion)\b"),
        re.compile(r"\bfrom (?:our|this) (?:conversation|chat)\b"),
        re.compile(r"\bwhat did we conclude\b"),
        re.compile(r"\bwhat did you recommend earlier\b"),
        re.compile(r"\bwhat have we discussed\b"),
        re.compile(r"\b(?:my|our|the) (?:previous|earlier|last) (?:question|message|answer|conversation)\b"),
        re.compile(r"\bearlier in (?:this|our) (?:conversation|chat)\b"),
        re.compile(r"\b(?:repeat|show|list) (?:me )?(?:all )?(?:my|the) (?:previous |earlier )?(?:questions|messages)\b"),
    )

    _FIRST_RE = re.compile(r"\b(?:first|1st|initial|earliest)\b")
    _PREVIOUS_RE = re.compile(r"\b(?:last|latest|previous|prior|most recent|just now|before this|one before)\b")

    def __init__(self, model: ChatModel | None = None):
        # Keep the constructor compatible with the existing bootstrap factory.
        self.model = model

    @staticmethod
    def _normalise(query: str) -> str:
        return " ".join((query or "").casefold().split()).strip(" .!?\t\n")

    def classify(self, query: str, conversation_history=None) -> str:
        value = self._normalise(query)
        if not value:
            return self.KNOWLEDGE
        if value in self._GENERAL_EXACT:
            return self.GENERAL
        if any(pattern.search(value) for pattern in self._MEMORY_PATTERNS):
            return self.MEMORY
        # A factual follow-up such as "what about that?" remains knowledge;
        # FollowUpResolver receives the same history to resolve its reference.
        return self.KNOWLEDGE

    def recall_target(self, query: str) -> str | None:
        """Return ``first`` / ``previous`` for ordinal recall questions.

        These can be answered deterministically from stored messages, which is
        more reliable than asking an LLM to find the first turn inside a
        truncated history window.
        """
        value = self._normalise(query)
        if self.classify(value) != self.MEMORY:
            return None
        if self._FIRST_RE.search(value):
            return self.RECALL_FIRST
        if self._PREVIOUS_RE.search(value):
            return self.RECALL_PREVIOUS
        return None

    def explain(self, query: str, conversation_history=None) -> dict[str, str]:
        intent = self.classify(query, conversation_history)
        reasons = {
            self.MEMORY: "explicit_conversation_recall",
            self.GENERAL: "casual_or_general_interaction",
            self.KNOWLEDGE: "factual_or_technical_knowledge_request",
        }
        return {"intent": intent, "reason": reasons[intent]}
