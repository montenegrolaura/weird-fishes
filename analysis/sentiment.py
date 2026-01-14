from nltk.sentiment import SentimentIntensityAnalyzer


def sentiment_by_song(lyrics_dict):
    """
    Compute VADER sentiment by averaging compound scores over lyric lines.
    This avoids saturation issues caused by analyzing full albums at once.
    """
    sia = SentimentIntensityAnalyzer()
    results = {}

    for song, text in lyrics_dict.items():
        # Split on non-empty lines (better for lyrics than sentences)
        lines = [line.strip() for line in text.splitlines() if line.strip()]

        if not lines:
            results[song] = {
                "compound": 0.0,
                "line_count": 0,
            }
            continue

        compound_scores = [
            sia.polarity_scores(line)["compound"]
            for line in lines
        ]

        avg_compound = sum(compound_scores) / len(compound_scores)

        results[song] = {
            "compound": avg_compound,
            "line_count": len(lines),
        }

    return results