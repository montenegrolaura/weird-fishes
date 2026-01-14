import os

from analysis.loader import load_texts
from analysis.word_stats import compute_word_statistics
from analysis.sentiment import sentiment_by_song


# === Correct folder for your album .txt files ===
ALBUM_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "data",
    "radiohead",
    "lyrics"
)

# Album durations converted to decimal minutes
ALBUM_DURATIONS_MIN = {
    "pablo_honey":        42 + 11/60,
    "ok_computer":        53 + 21/60,
    "kid_a":              49 + 56/60,
    "amnesiac":           43 + 57/60,
    "hail_to_the_thief":  56 + 35/60,
    "the_bends":          48 + 33/60,
    "in_rainbows":        42 + 39/60,
    "the_king_of_limbs":  37 + 34/60,
    "a_moon_shaped_pool": 52 + 31/60,
}


def main():
    # Load each album file (one album per .txt)
    albums = load_texts(ALBUM_DIR)
    print(f"Loaded albums: {', '.join(albums.keys())}\n")

    # Word statistics per album
    stats, global_freqs = compute_word_statistics(albums)

    print("=== Album Lexical Stats ===")
    for album, info in stats.items():
        total = info["total_tokens"]
        uniq = info["unique_words"]
        ttr = info["type_token_ratio"]

        print(f"\n--- {album} ---")
        print(f"Total words:        {total}")
        print(f"Unique words:       {uniq}")
        print(f"Type-token ratio:   {ttr:.3f}")

        # Words-per-minute and per-second
        if album in ALBUM_DURATIONS_MIN:
            mins = ALBUM_DURATIONS_MIN[album]
            wpm = total / mins
            wps = total / (mins * 60)
            print(f"Words per minute:   {wpm:.2f}")
            print(f"Words per second:   {wps:.3f}")

        # top content words
        top_words = info["top_words"][:10]
        print("Top content words:")
        for word, count in top_words:
            print(f"  {word:15} {count}")

    print("\n=== Global Most Common Words (all albums) ===")
    for word, count in global_freqs.most_common(25):
        print(f"{word:15} {count}")

    # Sentiment
    print("\n=== Sentiment per Album ===")
    senti = sentiment_by_song(albums)
    for album, scores in senti.items():
        print(f"\n--- {album} ---")
        print(f"neg:      {scores['neg']:.3f}")
        print(f"neu:      {scores['neu']:.3f}")
        print(f"pos:      {scores['pos']:.3f}")
        print(f"compound: {scores['compound']:.3f}")

    top_bi = info["top_bigrams"][:5]
    top_tri = info["top_trigrams"][:5]

    print("Top bigrams:")
    for phrase, count in top_bi:
        print(f"  {phrase:25} {count}")

    print("Top trigrams:")
    for phrase, count in top_tri:
        print(f"  {phrase:25} {count}")


if __name__ == "__main__":
    main()
