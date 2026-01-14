import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.metrics.pairwise import cosine_similarity  # noqa: E402

from analysis.loader import load_texts  # noqa: E402
from analysis.text_cleaning import tokenize, get_stopwords  # noqa: E402


ALBUM_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "data",
    "radiohead",
    "lyrics"
)

STOPWORDS = get_stopwords()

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


def tokenizer_no_stops(text):
    tokens = tokenize(text)
    return [t for t in tokens if t not in STOPWORDS]


def main():
    albums = load_texts(ALBUM_DIR)
    ordered = [a for a in ALBUM_ORDER if a in albums]

    corpus = [albums[name] for name in ordered]
    labels = [name.replace("_", " ").title() for name in ordered]

    vectorizer = TfidfVectorizer(
        tokenizer=tokenizer_no_stops,
        lowercase=True,
        token_pattern=None,
        min_df=2,
    )
    X = vectorizer.fit_transform(corpus)

    sim_matrix = cosine_similarity(X)

    plt.figure()
    plt.imshow(sim_matrix, interpolation="nearest")
    plt.colorbar(label="Cosine similarity")

    plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
    plt.yticks(range(len(labels)), labels)

    plt.title("Radiohead Albums – TF-IDF Similarity")
    plt.tight_layout()
    plt.savefig("album_similarity_heatmap.png")
    plt.close()


if __name__ == "__main__":
    main()
