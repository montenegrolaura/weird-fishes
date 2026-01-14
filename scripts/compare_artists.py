import os
import matplotlib

# headless backend: save PNGs, no GUI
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
OUTPUT_ROOT = os.path.join(THIS_DIR, "..", "outputs", "artists_comparison")

STOPWORDS = get_stopwords()

# Artists we want to compare – must match folder names in data/<artist>/lyrics
ARTISTS = ["radiohead", "taylor_swift", "bon_iver"]


def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)


def tokenizer_no_stops(text):
    tokens = tokenize(text)
    return [t for t in tokens if t not in STOPWORDS]


def main():
    ensure_dir(OUTPUT_ROOT)

    artist_names = []
    artist_texts = []
    artist_ttr = []
    artist_sentiment = []

    for artist in ARTISTS:
        lyrics_dir = os.path.join(DATA_ROOT, artist, "lyrics")
        if not os.path.isdir(lyrics_dir):
            print(f"!! Skipping {artist}: no directory {lyrics_dir}")
            continue

        print(f"=== Loading {artist} ===")
        albums = load_texts(lyrics_dir)
        if not albums:
            print(f"  No albums found for {artist}")
            continue

        # Combine all albums into one big text for this artist
        combined_text = "\n".join(albums.values())

        # --- Lexical stats (TTR) ---
        # Reuse your stats function album-wise, then aggregate
        stats, _ = compute_word_statistics(albums)

        # total tokens across all albums
        total_tokens = sum(info["total_tokens"] for info in stats.values())

        # unique word types across all albums
        vocab = set()
        for album_text in albums.values():
            vocab.update(tokenizer_no_stops(album_text))
        total_types = len(vocab)

        ttr = total_types / total_tokens if total_tokens > 0 else 0.0

        # --- Sentiment: average album-level compound sentiment ---
        senti = sentiment_by_song(albums)
        compounds = [info["compound"] for info in senti.values() if "compound" in info]
        if compounds:
            avg_compound = sum(compounds) / len(compounds)
        else:
            avg_compound = 0.0

        artist_names.append(artist.replace("_", " ").title())
        artist_texts.append(combined_text)
        artist_ttr.append(ttr)
        artist_sentiment.append(avg_compound)

        print(f"  {artist}: TTR={ttr:.3f}, compound={avg_compound:.3f}")

    if len(artist_names) < 2:
        print("Not enough artists to compare.")
        return

    # --- Scatter: Sentiment vs TTR per artist ---
    plt.figure()
    plt.scatter(artist_sentiment, artist_ttr)
    for x, y, name in zip(artist_sentiment, artist_ttr, artist_names):
        plt.annotate(name, (x, y), xytext=(3, 3), textcoords="offset points")
    plt.axvline(0, linestyle="--")
    plt.xlabel("VADER Compound Sentiment (artist-level average)")
    plt.ylabel("Type–Token Ratio (artist-wide)")
    plt.title("Artists – Sentiment vs Lexical Richness")
    plt.tight_layout()
    scatter_path = os.path.join(OUTPUT_ROOT, "artists_sentiment_vs_ttr.png")
    plt.savefig(scatter_path, dpi=200)
    plt.close()
    print(f"Saved {scatter_path}")

    # --- TF-IDF similarity between artists ---
    vectorizer = TfidfVectorizer(
        tokenizer=tokenizer_no_stops,
        lowercase=True,
        token_pattern=None,
        min_df=2,
    )
    X = vectorizer.fit_transform(artist_texts)
    sim = cosine_similarity(X)

    plt.figure()
    plt.imshow(sim, interpolation="nearest")
    plt.colorbar(label="Cosine similarity")
    plt.xticks(range(len(artist_names)), artist_names, rotation=45, ha="right")
    plt.yticks(range(len(artist_names)), artist_names)
    plt.title("Artist-level TF-IDF Similarity (All Lyrics Combined)")
    plt.tight_layout()
    heat_path = os.path.join(OUTPUT_ROOT, "artist_similarity_heatmap.png")
    plt.savefig(heat_path, dpi=200)
    plt.close()
    print(f"Saved {heat_path}")


if __name__ == "__main__":
    main()
