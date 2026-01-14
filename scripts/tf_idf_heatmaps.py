import os
import itertools
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402

from analysis.loader import load_texts  # noqa: E402
from analysis.text_cleaning import tokenize, get_stopwords  # noqa: E402


THIS_DIR = os.path.dirname(__file__)
ALBUM_DIR = os.path.join(THIS_DIR, "..", "data", "radiohead", "lyrics")
OUT_DIR = os.path.join(THIS_DIR, "..", "outputs", "shared_terms_heatmaps")
os.makedirs(OUT_DIR, exist_ok=True)

STOPWORDS = get_stopwords()

RADIOHEAD_ALBUM_ORDER = [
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


def tokenizer_no_stops(text: str):
    toks = tokenize(text)
    return [t for t in toks if t not in STOPWORDS]


def build_tfidf(albums: dict, min_df: int = 2):
    names = [k for k in RADIOHEAD_ALBUM_ORDER if k in albums] or sorted(albums.keys())
    corpus = [albums[n] for n in names]

    vectorizer = TfidfVectorizer(
        tokenizer=tokenizer_no_stops,
        lowercase=True,
        token_pattern=None,
        min_df=min_df,
    )
    X = vectorizer.fit_transform(corpus)  # albums x terms
    vocab = vectorizer.get_feature_names_out()
    return names, X, vocab


def top_shared_terms_for_pair(X, vocab, i: int, j: int, top_k: int = 15):
    ai = X.getrow(i).toarray().ravel()
    aj = X.getrow(j).toarray().ravel()

    shared = np.minimum(ai, aj)
    idxs = shared.argsort()[::-1]

    terms = []
    for idx in idxs:
        if shared[idx] <= 0:
            break
        terms.append((vocab[idx], shared[idx], ai[idx], aj[idx]))
        if len(terms) == top_k:
            break
    return terms


def most_similar_pairs(X, names, top_n: int = 8):
    # With L2-normalized TF-IDF, cosine similarity = dot product
    sim = (X @ X.T).toarray()
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            pairs.append((sim[i, j], i, j))
    pairs.sort(reverse=True, key=lambda x: x[0])
    return pairs[:top_n]


def plot_pair_shared_heatmap(album_a: str, album_b: str, terms, out_path: str):
    """
    Heatmap with rows = [album_a, album_b], cols = shared terms.
    Values = tf-idf weight in each album for each term.
    """
    cols = [t for t, _, _, _ in terms]
    a_vals = [a for _, _, a, _ in terms]
    b_vals = [b for _, _, _, b in terms]

    data = np.array([a_vals, b_vals])  # shape (2, n_terms)

    plt.figure(figsize=(max(8, 0.45 * len(cols)), 2.8))
    im = plt.imshow(data, aspect="auto")
    plt.colorbar(im, shrink=0.9, label="TF-IDF weight")

    plt.yticks([0, 1], [album_a.replace("_", " ").title(), album_b.replace("_", " ").title()])
    plt.xticks(range(len(cols)), cols, rotation=45, ha="right")

    plt.title(f"Top Shared TF-IDF Terms\n{album_a.replace('_',' ').title()} vs {album_b.replace('_',' ').title()}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def main(top_pairs: int = 8, top_shared_terms: int = 15, min_df: int = 2):
    albums = load_texts(ALBUM_DIR)
    if not albums:
        print("No albums found at:", ALBUM_DIR)
        return

    names, X, vocab = build_tfidf(albums, min_df=min_df)
    pairs = most_similar_pairs(X, names, top_n=top_pairs)

    print(f"Saving {len(pairs)} heatmaps to {OUT_DIR}")
    for sim, i, j in pairs:
        a = names[i]
        b = names[j]
        terms = top_shared_terms_for_pair(X, vocab, i, j, top_k=top_shared_terms)

        safe_name = f"{a}__{b}__sim_{sim:.3f}".replace(".", "p")
        out_path = os.path.join(OUT_DIR, f"shared_terms_{safe_name}.png")

        if not terms:
            print(f"Skipping {a} vs {b}: no shared terms found.")
            continue

        plot_pair_shared_heatmap(a, b, terms, out_path)
        print("Saved", out_path)


if __name__ == "__main__":
    main(top_pairs=8, top_shared_terms=15, min_df=2)