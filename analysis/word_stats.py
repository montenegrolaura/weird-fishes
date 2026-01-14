from collections import Counter
from .text_cleaning import tokenize, get_stopwords
from itertools import tee


def _window(seq, n):
    iters = tee(seq, n)
    for i, it in enumerate(iters):
        for _ in range(i):
            next(it, None)
    return zip(*iters)


def compute_word_statistics(lyrics_dict):
    stop_words = get_stopwords()
    global_counter = Counter()
    details = {}

    for song, text in lyrics_dict.items():
        tokens = tokenize(text)
        unique = set(tokens)

        filtered = [w for w in tokens if w not in stop_words]
        freqs = Counter(filtered)
        global_counter.update(filtered)

        # NEW: bigrams & trigrams (on filtered words)
        bigrams = Counter(" ".join(bg) for bg in _window(filtered, 2))
        trigrams = Counter(" ".join(tg) for tg in _window(filtered, 3))

        details[song] = {
            "total_tokens": len(tokens),
            "unique_words": len(unique),
            "type_token_ratio": len(unique) / len(tokens) if tokens else 0,
            "top_words": freqs.most_common(20),
            "top_bigrams": bigrams.most_common(20),
            "top_trigrams": trigrams.most_common(20),
        }

    return details, global_counter
