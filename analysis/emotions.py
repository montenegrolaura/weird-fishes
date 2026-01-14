from collections import Counter
from typing import Dict
from nrclex import NRCLex

EMOTIONS = [
    "anger",
    "fear",
    "anticipation",
    "trust",
    "surprise",
    "sadness",
    "joy",
    "disgust",
]


def emotion_distribution(text: str) -> Dict[str, float]:
    """
    Returns normalized emotion scores for NRC emotions.
    Each value is the proportion of emotion-tagged words that fall into that emotion.
    """
    nrc = NRCLex(text)
    counts = Counter(nrc.raw_emotion_scores)

    total = sum(counts[e] for e in EMOTIONS)
    if total == 0:
        return {e: 0.0 for e in EMOTIONS}

    return {e: counts[e] / total for e in EMOTIONS}