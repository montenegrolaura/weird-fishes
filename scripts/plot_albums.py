import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analysis.loader import load_texts  # noqa: E402
from analysis.word_stats import compute_word_statistics  # noqa: E402
from analysis.sentiment import sentiment_by_song  # noqa: E402


# Folder with album .txt files
ALBUM_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "data",
    "radiohead",
    "lyrics"
)

# Same durations as your analyze_albums script
ALBUM_DURATIONS_MIN = {
    "pablo_honey":        42 + 11/60,
    "the_bends":          48 + 33/60,
    "ok_computer":        53 + 21/60,
    "kid_a":              49 + 56/60,
    "amnesiac":           43 + 57/60,
    "hail_to_the_thief":  56 + 35/60,
    "in_rainbows":        42 + 39/60,
    "the_king_of_limbs":  37 + 34/60,
    "a_moon_shaped_pool": 52 + 31/60,
}

# Chronological order for nicer plots
ALBUM_ORDER = [
    "pablo_honey",
    "the_bends",
    "ok_computer",
    "kid_a",
    "amnesiac",
    "hail_to_the_thief",
    "in_rainbows",
    "the_king_of_limbs",
    "a_moon_shaped_pool",
]


def main():
    albums = load_texts(ALBUM_DIR)
    stats, _ = compute_word_statistics(albums)
    senti = sentiment_by_song(albums)

    # Make sure we only plot albums that actually exist
    ordered_albums = [a for a in ALBUM_ORDER if a in albums]

    titles = []
    wpm_values = []
    ttr_values = []
    sent_compound_values = []

    for album in ordered_albums:
        info = stats[album]
        total_tokens = info["total_tokens"]
        ttr = info["type_token_ratio"]
        duration_min = ALBUM_DURATIONS_MIN.get(album)

        if duration_min:
            wpm = total_tokens / duration_min
        else:
            wpm = None

        titles.append(album.replace("_", " ").title())
        wpm_values.append(wpm)
        ttr_values.append(ttr)
        sent_compound_values.append(senti[album]["compound"])

    # --- Plot 1: Words per Minute per album ---
    plt.figure()
    plt.bar(titles, wpm_values)
    plt.ylabel("Words per minute")
    plt.title("Radiohead – Words per Minute by Album")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("wpm_by_album.png")
    plt.close()
    # plt.show()

    # --- Plot 2: Type–Token Ratio per album ---
    plt.figure()
    plt.bar(titles, ttr_values)
    plt.ylabel("Type–Token Ratio")
    plt.title("Radiohead – Lexical Richness by Album")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("ttr_by_album.png")
    plt.close()
    # plt.show()

    # --- Plot 3: Sentiment (compound) per album ---
    plt.figure()
    plt.bar(titles, sent_compound_values)
    plt.ylabel("VADER Compound Sentiment")
    plt.title("Radiohead – Sentiment by Album")
    plt.xticks(rotation=45, ha="right")
    plt.axhline(0, linestyle="--")  # neutral line
    plt.tight_layout()
    plt.savefig("sentiment_by_album.png")
    plt.close()
    # plt.show()


if __name__ == "__main__":
    main()
