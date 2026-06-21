"""
Rule-based profanity classifier.
Kept in its own module so pickle can resolve the class from both
train_models.py and app.py.
"""

import re
import numpy as np

MASK_CHARS = "*.#@_"
LEET_EQUIV = {"o": "0", "i": "1", "e": "3", "a": "4", "s": "5", "b": "8"}


class RuleBasedClassifier:
    """Flags text containing a word from a profanity list. Each letter in a
    listed word also matches common leetspeak digits and masking symbols,
    so variants like f*ck or sh1t are still caught. Boundaries are checked
    against surrounding letters rather than \\b, since \\b breaks when a
    match ends on a mask symbol (e.g. the trailing '*' in "f***")."""

    def __init__(self, profanity_words: list):
        self.words = [w.lower().strip() for w in profanity_words if w.strip()]
        self._word_regexes = {w: re.compile(self._word_pattern(w), re.IGNORECASE) for w in self.words}
        self.pattern = self._build_pattern()

    def _char_class(self, char: str) -> str:
        options = char + MASK_CHARS + LEET_EQUIV.get(char, "")
        return f"[{re.escape(options)}]"

    def _word_pattern(self, word: str) -> str:
        return "".join(self._char_class(c) for c in word)

    def _build_pattern(self):
        if not self.words:
            return None
        alternation = "|".join(self._word_pattern(w) for w in self.words)
        return re.compile(r"(?<![A-Za-z])(" + alternation + r")(?![A-Za-z])", re.IGNORECASE)

    def predict_single(self, text: str) -> int:
        if self.pattern is None:
            return 0
        return 1 if self.pattern.search(text) else 0

    def predict(self, texts) -> np.ndarray:
        return np.array([self.predict_single(t) for t in texts])

    def canonicalize(self, text: str) -> str:
        """Replace masked/leetspeak profanity with its dictionary spelling
        (e.g. f**k, sh1t -> fuck, shit) so the ML models can learn from and
        recognize obfuscated profanity too, not just the regex baseline."""
        if self.pattern is None:
            return text

        def _replace(match):
            span = match.group()
            for word, regex in self._word_regexes.items():
                if len(word) == len(span) and regex.fullmatch(span):
                    return word
            return span

        return self.pattern.sub(_replace, text)