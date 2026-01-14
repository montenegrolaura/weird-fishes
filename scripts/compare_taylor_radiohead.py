import os
import matplotlib

# Use non-GUI backend so we only save images
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.metrics.pairwise import cosine_similarity  # noqa: E402

from analysis.loader import load_texts  # noqa: E402
from analysis.word_stats import compute_word_statistics  # noqa: E402
from analysis.sentiment import sentiment_by_song  # noqa: E402
from analysis.text_cleaning import tokenize, get_stopwords  # noqa: E402


THIS_DIR = os.path.dirname(__file__)
DATA_ROOT = os.path.join(THIS_DIR, "..", "data")
OUTPUT_DIR = os.path.join(THIS_DIR, "..", "outputs", "radiohead_vs_taylor")

STOPWORDS = get_stopwords()

ARTIST_RADIOHEAD = "radiohead"
ARTIST_TAYLOR = "taylor_swift"


def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)


def tokenizer_no_stops(text):
    tokens = tokenize(text)
    return [t for t in tokens if t not in STOPWORDS]


def load_albums_for_artist(artist_key):
    """Load album texts from data/<artist>/lyrics/*.txt."""
    lyrics_dir = os.path.join(DATA_ROOT, artist_key, "lyrics")
    if not os.path.isdir(lyrics_dir):
        print("!! No lyrics directory for", artist_key, "at", lyrics_dir)
        return {}
    albums = load_texts(lyrics_dir)
    if not albums:
        print("!! No album files found for", artist_key)
    return albums


def compute_album_stats(albums, album_order=None):
    """
    Returns:
      ordered_keys: list of album keys in chosen order
      titles: pretty titles
      ttr_values: list of type–token ratios
      sentiment_values: list of compound sentiment scores
    """
    stats, _ = compute_word_statistics(albums)
    senti = sentiment_by_song(albums)

    if album_order:
        ordered_keys = [k for k in album_order if k in albums]
    else:
        ordered_keys = sorted(albums.keys())

    titles = []
    ttr_values = []
    sentiment_values = []

    for key in ordered_keys:
        pretty = key.replace("_", " ").title()
        titles.append(pretty)

        info = stats[key]
        ttr_values.append(info["type_token_ratio"])

        s_info = senti[key]
        sentiment_values.append(s_info["compound"])

    return ordered_keys, titles, ttr_values, sentiment_values


def plot_sentiment_trajectories(
    titles_rh, sentiments_rh, titles_ts, sentiments_ts, out_path
):
    """One figure, two subplots: sentiment by album for each artist."""
    plt.figure(figsize=(10, 6))

    # Radiohead
    plt.subplot(2, 1, 1)
    x_rh = list(range(len(titles_rh)))
    plt.plot(x_rh, sentiments_rh, marker="o")
    plt.axhline(0, linestyle="--", linewidth=0.8)
    plt.xticks(x_rh, titles_rh, rotation=45, ha="right")
    plt.ylabel("VADER Compound")
    plt.title("Radiohead – Sentiment by Album")

    # Taylor Swift
    plt.subplot(2, 1, 2)
    x_ts = list(range(len(titles_ts)))
    plt.plot(x_ts, sentiments_ts, marker="o", color="tab:orange")
    plt.axhline(0, linestyle="--", linewidth=0.8)
    plt.xticks(x_ts, titles_ts, rotation=45, ha="right")
    plt.ylabel("VADER Compound")
    plt.title("Taylor Swift – Sentiment by Album")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_cross_artist_heatmap(
    albums_rh, order_rh, albums_ts, order_ts, out_path
):
    """
    Build TF-IDF album vectors for both artists and plot a heatmap:
    rows = Taylor albums, cols = Radiohead albums.
    """
    # Build corpus in consistent order
    texts_rh = [albums_rh[k] for k in order_rh]
    texts_ts = [albums_ts[k] for k in order_ts]

    corpus = texts_ts + texts_rh  # TS first, then RH

    vectorizer = TfidfVectorizer(
        tokenizer=tokenizer_no_stops,
        lowercase=True,
        token_pattern=None,
        min_df=2,
    )
    X = vectorizer.fit_transform(corpus)

    # Split back into blocks
    n_ts = len(order_ts)
    n_rh = len(order_rh)

    X_ts = X[0:n_ts]
    X_rh = X[n_ts : n_ts + n_rh]

    # similarity: TS (rows) vs RH (cols)
    sim = cosine_similarity(X_ts, X_rh)

    plt.figure(figsize=(8, 6))
    plt.imshow(sim, interpolation="nearest")
    plt.colorbar(label="Cosine similarity")

    xticks = [k.replace("_", " ").title() for k in order_rh]
    yticks = [k.replace("_", " ").title() for k in order_ts]

    plt.xticks(range(n_rh), xticks, rotation=45, ha="right")
    plt.yticks(range(n_ts), yticks)

    plt.title("Taylor Swift vs Radiohead – Album TF-IDF Similarity")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    ensure_dir(OUTPUT_DIR)

    # --- Load both artists ---
    albums_rh = load_albums_for_artist(ARTIST_RADIOHEAD)
    albums_ts = load_albums_for_artist(ARTIST_TAYLOR)

    if not albums_rh:
        print("No Radiohead albums found; aborting.")
        return
    if not albums_ts:
        print("No Taylor Swift albums found; aborting.")
        return

    # Radiohead album order (chronological, adjust if needed)
    rh_order = [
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
    rh_order = [k for k in rh_order if k in albums_rh]

    # Taylor Swift album order – you should update this to match your filenames
    # Example (adjust to your actual .txt names):
    ts_order = [
        # "taylor_swift",
        # "fearless",
        # "speak_now",
        # "red",
        # "1989",
        # "reputation",
        # "lover",
        # "folklore",
        # "evermore",
        # "midnights",
    ]
    # If not filled, fall back to sorted filenames
    if ts_order:
        ts_order = [k for k in ts_order if k in albums_ts]
    else:
        ts_order = sorted(albums_ts.keys())

    # --- Compute stats for both ---
    rh_keys, rh_titles, rh_ttr, rh_sent = compute_album_stats(albums_rh, rh_order)
    ts_keys, ts_titles, ts_ttr, ts_sent = compute_album_stats(albums_ts, ts_order)

    # --- Sentiment trajectories plot ---
    senti_out = os.path.join(OUTPUT_DIR, "sentiment_trajectories_radiohead_taylor.png")
    plot_sentiment_trajectories(rh_titles, rh_sent, ts_titles, ts_sent, senti_out)
    print("Saved", senti_out)

    # --- Cross-artist album similarity heatmap ---
    heat_out = os.path.join(OUTPUT_DIR, "heatmap_taylor_vs_radiohead.png")
    if rh_keys and ts_keys:
        plot_cross_artist_heatmap(albums_rh, rh_keys, albums_ts, ts_keys, heat_out)
        print("Saved", heat_out)
    else:
        print("Not enough albums to build cross-artist heatmap.")


if __name__ == "__main__":
    main()
