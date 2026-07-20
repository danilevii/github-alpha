from __future__ import annotations

import re

CATEGORIES = {
    "adoption": ("getting started", "how do i use", "new to"),
    "errors_failures": ("error", "broken", "timeout", "exception"),
    "migration": ("migrate", "upgrade from", "moving from"),
    "advanced_usage": ("scaling", "optimization", "production deployment"),
    "pricing_billing": ("pricing", "invoice", "billing"),
    "integration": ("integrate", "connector", "with kubernetes"),
}


def classify_question(text: str) -> tuple[str, float]:
    lowered = re.sub(r"\s+", " ", text.lower())
    matches = [(category, phrase) for category, phrases in CATEGORIES.items() for phrase in phrases
               if phrase in lowered]
    if not matches:
        return "adoption", 0.35
    category, phrase = max(matches, key=lambda item: len(item[1]))
    return category, min(0.99, 0.72 + len(phrase) / 100)

