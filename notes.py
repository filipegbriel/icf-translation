"""Match recognized German speech against the pastor's notes and return the
pre-translated English for the passage the speaker is on."""
import collections
import difflib
import pathlib
import re

WORD = re.compile(r"[a-zäöüß0-9]+")
Match = collections.namedtuple("Match", "english coverage pairs")


def norm_words(text):
    return WORD.findall(text.lower())


class Notes:
    def __init__(self, pairs, min_coverage=0.6, lookahead_words=250, lookback_words=40):
        self.pairs = pairs                      # [(german, english), ...] in sermon order
        self.min_coverage = min_coverage
        self.lookahead = lookahead_words
        self.lookback = lookback_words
        self.words, self.owner, self.pair_len = [], [], []
        for index, (german, _) in enumerate(pairs):
            words = norm_words(german)
            self.pair_len.append(max(1, len(words)))
            self.words += words
            self.owner += [index] * len(words)
        self.vocab = sorted(set(self.words))
        self.vocab_set = set(self.vocab)
        self.pos = 0                            # where in the notes the speaker is
        self.shown = set()                      # pairs whose English was already displayed
        self._cache = {}

    @classmethod
    def load(cls, path, **kwargs):
        pairs = []
        for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "|||" not in line:
                continue
            german, english = (part.strip() for part in line.split("|||", 1))
            if german and english:
                pairs.append((german, english))
        if not pairs:
            raise ValueError(f"No 'German ||| English' lines found in {path}")
        return cls(pairs, **kwargs)

    def _snap(self, word):
        """Map a misheard word to the closest word in the notes (Eremus -> Eremos)."""
        if word in self.vocab_set or len(word) < 4:
            return word
        if word not in self._cache:
            close = difflib.get_close_matches(word, self.vocab, n=1, cutoff=0.8)
            self._cache[word] = close[0] if close else word
        return self._cache[word]

    def _align(self, spoken, lo, hi):
        matcher = difflib.SequenceMatcher(None, spoken, self.words[lo:hi], autojunk=False)
        blocks = [b for b in matcher.get_matching_blocks() if b.size >= 2]
        if not blocks:
            return 0.0, 0, 0
        first = lo + blocks[0].b
        last = lo + blocks[-1].b + blocks[-1].size
        if last - first > 1.5 * len(spoken) + 4:        # matches scattered too widely
            return 0.0, 0, 0
        return sum(b.size for b in blocks) / len(spoken), first, last

    def match(self, german):
        """Returns Match(english, coverage, pairs) or None if the speaker is off script.
        english is '' when everything covered was already shown (a continuation)."""
        spoken = [self._snap(w) for w in norm_words(german)]
        if len(spoken) < 3:
            return None
        total = len(self.words)
        lo = max(0, self.pos - self.lookback)
        hi = min(total, self.pos + self.lookahead)
        coverage, first, last = self._align(spoken, lo, hi)          # near where we are
        if coverage < self.min_coverage:
            coverage, first, last = self._align(spoken, 0, total)    # anywhere (stricter)
            if coverage < self.min_coverage + 0.15:
                return None
        inside = collections.Counter(self.owner[i] for i in range(first, last))
        covered = [p for p in sorted(inside) if inside[p] / self.pair_len[p] >= 0.4]
        if not covered:
            return None
        fresh = [p for p in covered if p not in self.shown]
        self.shown.update(covered)
        self.pos = last
        return Match(" ".join(self.pairs[p][1] for p in fresh), coverage, covered)
