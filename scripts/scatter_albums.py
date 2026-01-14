import os
import matplotlib
matplotlib.use("Agg")  # save PNGs only, no GUI
import matplotlib.pyplot as plt  # noqa: E402

from analysis.loader import load_texts  # noqa: E402
from analysis.word_stats import compute_word_statistics  # noqa: E402
from analysis.sentiment import sentiment_by_song  # noqa: E402


ALBUM_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "data",
    "radiohead",
    "lyrics"
)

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

    ordered = [a for a in ALBUM_ORDER if a in albums]

    x_sent = []   # compound sentiment
    y_ttr = []    # type-token ratio
    labels = []

    for album in ordered:
        labels.append(album.replace("_", " ").title())
        x_sent.append(senti[album]["compound"])
        y_ttr.append(stats[album]["type_token_ratio"])

    plt.figure()
    plt.scatter(x_sent, y_ttr)

    # annotate each point with album name
    for x, y, label in zip(x_sent, y_ttr, labels):
        plt.annotate(label, (x, y), xytext=(3, 3), textcoords="offset points")

    plt.axvline(0, linestyle="--")  # neutral sentiment
    plt.xlabel("VADER Compound Sentiment")
    plt.ylabel("Type–Token Ratio")
    plt.title("Radiohead Albums – Sentiment vs Lexical Richness")
    plt.tight_layout()
    plt.savefig("scatter_sentiment_vs_ttr.png")
    plt.close()


if __name__ == "__main__":
    main()
