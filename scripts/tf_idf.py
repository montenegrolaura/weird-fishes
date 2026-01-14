import os
import itertools
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from analysis.loader import load_texts
from analysis.text_cleaning import tokenize, get_stopwords

# -----------------------------
# Config
# -----------------------------
ALBUM_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "data",
    "radiohead",
    "lyrics",
)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "tfidf_debug")
os.makedirs(OUTPUT_DIR, exist_ok=True)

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
    tokens = tokenize(text)
    return [t for t in tokens if t not in STOPWORDS]


# -----------------------------
# TF-IDF helpers
# -----------------------------
def build_tfidf(albums: dict, min_df: int = 2):
    names = [k for k in RADIOHEAD_ALBUM_ORDER if k in albums] or sorted(albums.keys())
    corpus = [albums[n] for n in names]

    vectorizer = TfidfVectorizer(
        tokenizer=tokenizer_no_stops,
        lowercase=True,
        token_pattern=None,
        min_df=min_df,
    )
    X = vectorizer.fit_transform(corpus)  # (n_albums, n_terms)
    vocab = vectorizer.get_feature_names_out()
    return names, X, vocab, vectorizer


def top_terms_for_album(X, vocab, idx: int, top_k: int = 15):
    row = X.getrow(idx).toarray().ravel()
    idxs = row.argsort()[::-1]
    out = []
    for j in idxs:
        if row[j] <= 0:
            break
        out.append((vocab[j], row[j]))
        if len(out) == top_k:
            break
    return out


def top_shared_terms_for_pair(X, vocab, i: int, j: int, top_k: int = 12):
    """
    Shared terms between docs i and j using elementwise min(TFIDF_i, TFIDF_j).
    Returns (term, shared_score, tfidf_i, tfidf_j).
    """
    ai = X.getrow(i).toarray().ravel()
    aj = X.getrow(j).toarray().ravel()

    shared = np.minimum(ai, aj)
    idxs = shared.argsort()[::-1]

    out = []
    for k in idxs:
        if shared[k] <= 0:
            break
        out.append((vocab[k], shared[k], ai[k], aj[k]))
        if len(out) == top_k:
            break
    return out


def build_top_terms_matrix(names, X, vocab, top_k: int = 15):
    """
    Builds a DataFrame matrix:
      rows = albums
      cols = union of each album's top_k tf-idf terms
      values = tf-idf weight for that term in that album
    """
    # Gather top terms per album
    top_terms_map = {}
    for i, album in enumerate(names):
        top_terms_map[album] = top_terms_for_album(X, vocab, i, top_k=top_k)

    # Union of all top terms
    union_terms = sorted({term for terms in top_terms_map.values() for term, _ in terms})

    # Map vocab term -> column index in X
    vocab_index = {term: j for j, term in enumerate(vocab)}
    M = np.zeros((len(names), len(union_terms)), dtype=float)

    for i, album in enumerate(names):
        for col, term in enumerate(union_terms):
            j = vocab_index.get(term)
            if j is not None:
                M[i, col] = X[i, j]

    df = pd.DataFrame(M, index=names, columns=union_terms)
    return df, top_terms_map


# -----------------------------
# Main
# -----------------------------
def main(min_df: int = 2, top_k_terms: int = 15, top_k_shared: int = 12):
    albums = load_texts(ALBUM_DIR)
    if not albums:
        print("No albums found in:", ALBUM_DIR)
        return

    names, X, vocab, _ = build_tfidf(albums, min_df=min_df)
    print(f"TF-IDF matrix shape: {X.shape} (albums x terms)\n")

    # Part A: Print top terms per album
    for i, name in enumerate(names):
        print(f"=== Top {top_k_terms} TF-IDF terms for {name} ===")
        for term, score in top_terms_for_album(X, vocab, i, top_k=top_k_terms):
            print(f"{term:20} {score:.4f}")
        print()

    # Part B: Save "top terms matrix" CSV (albums x union of top terms)
    df_matrix, _ = build_top_terms_matrix(names, X, vocab, top_k=top_k_terms)
    out_csv = os.path.join(OUTPUT_DIR, f"radiohead_tfidf_top_terms_matrix_top{top_k_terms}_mindf{min_df}.csv")
    df_matrix.to_csv(out_csv)
    print("Saved top-terms matrix CSV ->", out_csv)
    print()

    # Part C: Print top shared terms for every album pair
    for i, j in itertools.combinations(range(len(names)), 2):
        a = names[i]
        b = names[j]
        shared_terms = top_shared_terms_for_pair(X, vocab, i, j, top_k=top_k_shared)

        print(f"=== Shared terms: {a}  <->  {b} ===")
        if not shared_terms:
            print("  (no shared terms above 0 with current min_df/stopwords)\n")
            continue

        for term, shared_score, ai, aj in shared_terms:
            print(f"{term:18} shared={shared_score:.4f}  {a}={ai:.4f}  {b}={aj:.4f}")
        print()


if __name__ == "__main__":
    # You can tweak these:
    # - min_df=1 includes rarer terms
    # - top_k_terms controls per-album top terms and matrix columns (union)
    # - top_k_shared controls shared-terms printed per pair
    main(min_df=2, top_k_terms=15, top_k_shared=12)