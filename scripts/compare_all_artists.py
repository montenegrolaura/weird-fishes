import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis.loader import load_texts
from analysis.sentiment import sentiment_by_song


DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "data")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "sentiment_by_artist")

ARTISTS = {
    "radiohead": {
        "color": "tab:blue",
        "order": [
            "pablo_honey",
            "the_bends",
            "ok_computer",
            "kid_a",
            "amnesiac",
            "hail_to_the_thief",
            "in_rainbows",
            "the_king_of_limbs",
            "a_moon_shaped_pool",
        ],
    },
    "taylor_swift": {
        "color": "tab:orange",
        "order": [
            "debut",
            "fearless",
            "speak_now",
            "red",
            "1989",
            "reputation",
            "lover",
            "folklore",
            "evermore",
            "midnights",
            "ttpd",
            "tloas",
        ],
    },
    "bon_iver": {
        "color": "tab:green",
        "order": [
            "for_emma",
            "bon_iver",
            "22_a_million",
            "i_i",
            "sable_fable",
        ],
    },
}


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def plot_sentiment(titles, sentiments, artist_name, color, out_path):
    plt.figure(figsize=(8, 4))
    x = range(len(titles))

    plt.plot(x, sentiments, marker="o", color=color)
    plt.axhline(0, linestyle="--", linewidth=0.8)

    plt.xticks(x, titles, rotation=45, ha="right")
    plt.ylabel("VADER Compound Sentiment")
    plt.title(f"{artist_name} – Sentiment by Album")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    ensure_dir(OUTPUT_DIR)

    for artist, cfg in ARTISTS.items():
        lyrics_dir = os.path.join(DATA_ROOT, artist, "lyrics")
        if not os.path.isdir(lyrics_dir):
            print(f"Skipping {artist}: no lyrics directory")
            continue

        albums = load_texts(lyrics_dir)
        sentiments = sentiment_by_song(albums)

        # enforce chronological order
        ordered_keys = [k for k in cfg["order"] if k in albums]

        titles = [k.replace("_", " ").title() for k in ordered_keys]
        values = [sentiments[k]["compound"] for k in ordered_keys]

        out_path = os.path.join(OUTPUT_DIR, f"sentiment_{artist}.png")
        plot_sentiment(
            titles,
            values,
            artist.replace("_", " ").title(),
            cfg["color"],
            out_path,
        )

        print("Saved", out_path)


if __name__ == "__main__":
    main()