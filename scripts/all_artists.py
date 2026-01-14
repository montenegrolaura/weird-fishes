import os
import matplotlib

# headless backend: save images, no GUI
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from wordcloud import WordCloud  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.metrics.pairwise import cosine_similarity  # noqa: E402

from analysis.loader import load_texts  # noqa: E402
from analysis.word_stats import compute_word_statistics  # noqa: E402
from analysis.sentiment import sentiment_by_song  # noqa: E402
from analysis.text_cleaning import tokenize, get_stopwords  # noqa: E402


# Root paths
THIS_DIR = os.path.dirname(__file__)
DATA_ROOT = os.path.join(THIS_DIR, "..", "data")
OUTPUT_ROOT = os.path.join(THIS_DIR, "..", "outputs")

STOPWORDS = get_stopwords()


# --- Artist configuration ----------------------------------------------------

ARTISTS = {
    "radiohead": {
        "album_order": [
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
        # same minutes you gave earlier:
        "durations_min": {
            "pablo_honey":        42 + 11/60,
            "ok_computer":        53 + 21/60,
            "kid_a":              49 + 56/60,
            "amnesiac":           43 + 57/60,
            "hail_to_the_thief":  56 + 35/60,
            "the_bends":          48 + 33/60,
            "in_rainbows":        42 + 39/60,
            "the_king_of_limbs":  37 + 34/60,
            "a_moon_shaped_pool": 52 + 31/60,
        },
    },
    # For these two, start simple: no durations yet,
    # you can fill them in later once you have album lengths.
    "taylor_swift": {
        "album_order": [],  # will default to sorted filenames
        "durations_min": {},
    },
    "bon_iver": {
        "album_order": [],
        "durations_min": {},
    },
}


# --- Helper functions --------------------------------------------------------


def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)


def tokenizer_no_stops(text):
    tokens = tokenize(text)
    return [t for t in tokens if t not in STOPWORDS]


def plot_bars(values, labels, ylabel, title, out_path, zero_line=False):
    plt.figure()
    plt.bar(labels, values)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(rotation=45, ha="right")
    if zero_line:
        plt.axhline(0, linestyle="--")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def build_wordcloud(text, out_path, title=None):
    tokens = [t for t in tokenize(text) if t not in STOPWORDS]
    joined = " ".join(tokens)
    wc = WordCloud(
        width=1600,
        height=900,
        background_color="white",
        collocations=False,
    ).generate(joined)
    plt.figure(figsize=(10, 6))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def run_for_artist(artist_key, config):
    print(f"\n=== Running analyses for {artist_key} ===")

    lyrics_dir = os.path.join(DATA_ROOT, artist_key, "lyrics")
    if not os.path.isdir(lyrics_dir):
        print(f"  !! Skipping {artist_key}: no directory {lyrics_dir}")
        return

    out_dir = os.path.join(OUTPUT_ROOT, artist_key)
    ensure_dir(out_dir)

    # --- Load data ---
    albums = load_texts(lyrics_dir)
    if not albums:
        print(f"  !! No lyrics found in {lyrics_dir}")
        return

    # Respect album order if provided, else sort by name
    order = config.get("album_order") or sorted(albums.keys())
    order = [a for a in order if a in albums]

    # --- Core stats & sentiment ---
    stats, _ = compute_word_statistics(albums)
    senti = sentiment_by_song(albums)

    titles = []
    wpm_values = []
    ttr_values = []
    compound_values = []

    durations = config.get("durations_min") or {}

    for album in order:
        info = stats[album]
        total_tokens = info["total_tokens"]
        ttr = info["type_token_ratio"]
        compound = senti[album]["compound"]

        pretty = album.replace("_", " ").title()
        titles.append(pretty)
        ttr_values.append(ttr)
        compound_values.append(compound)

        dur = durations.get(album)
        if dur:
            wpm_values.append(total_tokens / dur)
        else:
            wpm_values.append(None)

    # --- WPM (only if some durations exist) ---
    if any(v is not None for v in wpm_values):
        # replace None with 0 just for plotting (or you could skip those bars)
        wpm_plot_values = [v if v is not None else 0 for v in wpm_values]
        plot_bars(
            wpm_plot_values,
            titles,
            "Words per minute",
            f"{artist_key.title()} – Words per Minute by Album",
            os.path.join(out_dir, "wpm_by_album.png"),
        )

    # --- Type–Token Ratio per album ---
    plot_bars(
        ttr_values,
        titles,
        "Type–Token Ratio",
        f"{artist_key.title()} – Lexical Richness by Album",
        os.path.join(out_dir, "ttr_by_album.png"),
    )

    # --- Sentiment (compound) per album ---
    plot_bars(
        compound_values,
        titles,
        "VADER Sentiment (Overall Good/Bad)",
        f"{artist_key.title()} – Sentiment by Album",
        os.path.join(out_dir, "sentiment_by_album.png"),
        zero_line=True,
    )

    # --- Scatter: Sentiment vs TTR ---
    plt.figure()
    plt.scatter(compound_values, ttr_values)
    for x, y, label in zip(compound_values, ttr_values, titles):
        plt.annotate(label, (x, y), xytext=(3, 3), textcoords="offset points")
    plt.axvline(0, linestyle="--")
    plt.xlabel("VADER Compound Sentiment")
    plt.ylabel("Type–Token Ratio")
    plt.title(f"{artist_key.title()} – Sentiment vs Lexical Richness")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "scatter_sentiment_vs_ttr.png"), dpi=200)
    plt.close()

    # --- TF-IDF album similarity heatmap ---
    if len(order) > 1:
        corpus = [albums[a] for a in order]
        vectorizer = TfidfVectorizer(
            tokenizer=tokenizer_no_stops,
            lowercase=True,
            token_pattern=None,
            min_df=2,
        )
        X = vectorizer.fit_transform(corpus)
        sim = cosine_similarity(X)
        plt.figure()
        plt.imshow(sim, interpolation="nearest")
        plt.colorbar(label="Cosine similarity")
        plt.xticks(range(len(order)), [a.replace("_", " ").title() for a in order],
                   rotation=45, ha="right")
        plt.yticks(range(len(order)), [a.replace("_", " ").title() for a in order])
        plt.title(f"{artist_key.title()} – Album TF-IDF Similarity")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "album_similarity_heatmap.png"), dpi=200)
        plt.close()
    else:
        print("  (Only one album found; skipping heatmap.)")

    # --- Regular word clouds, per album ---
    for album in order:
        pretty = album.replace("_", " ").title()
        filename = f"wordcloud_{album}.png"
        out_path = os.path.join(out_dir, filename)
        print(f"  Building word cloud for {artist_key} – {pretty} -> {filename}")
        build_wordcloud(albums[album], out_path, pretty)

    print(f"=== Done with {artist_key} ===")


def main():
    ensure_dir(OUTPUT_ROOT)
    for artist_key, config in ARTISTS.items():
        run_for_artist(artist_key, config)


if __name__ == "__main__":
    main()
