import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402

from analysis.loader import load_texts  # noqa: E402
from analysis.text_cleaning import tokenize, get_stopwords  # noqa: E402


THIS_DIR = os.path.dirname(__file__)
ALBUM_DIR = os.path.join(THIS_DIR, "..", "data", "radiohead", "lyrics")
OUT_DIR = os.path.join(THIS_DIR, "..", "outputs", "tfidf_matrices")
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
    X = vectorizer.fit_transform(corpus)
    vocab = vectorizer.get_feature_names_out()
    return names, X.toarray(), vocab


def top_terms_for_album_row(row: np.ndarray, vocab: np.ndarray, top_k: int):
    idxs = row.argsort()[::-1][:top_k]
    terms = [vocab[i] for i in idxs if row[i] > 0]
    scores = [row[i] for i in idxs if row[i] > 0]
    return terms, scores


def plot_word_matrix(names, top_words_matrix, out_path: str, title: str):
    n_rows = len(names)
    n_cols = len(top_words_matrix[0])

    fig_w = max(10, 1.1 * n_cols)
    fig_h = max(6, 0.7 * n_rows)
    plt.figure(figsize=(fig_w, fig_h))
    ax = plt.gca()
    ax.axis("off")

    col_labels = [f"#{i+1}" for i in range(n_cols)]
    row_labels = [n.replace("_", " ").title() for n in names]

    table = ax.table(
        cellText=top_words_matrix,
        rowLabels=row_labels,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.4)

    plt.title(title, pad=20)
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close()


def plot_score_heatmap(names, scores_matrix, out_path: str, title: str):
    data = np.array(scores_matrix, dtype=float)
    plt.figure(figsize=(max(10, 1.1 * data.shape[1]), max(6, 0.7 * data.shape[0])))
    im = plt.imshow(data, aspect="auto")
    plt.colorbar(im, shrink=0.9, label="TF-IDF score")

    plt.yticks(range(len(names)), [n.replace("_", " ").title() for n in names])
    plt.xticks(range(data.shape[1]), [f"#{i+1}" for i in range(data.shape[1])])
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close()


def main(top_k: int = 15, min_df: int = 2, also_plot_scores: bool = True):
    albums = load_texts(ALBUM_DIR)
    if not albums:
        print("No albums found at:", ALBUM_DIR)
        return

    names, X_dense, vocab = build_tfidf(albums, min_df=min_df)

    top_words_matrix = []
    top_scores_matrix = []

    for i, album in enumerate(names):
        terms, scores = top_terms_for_album_row(X_dense[i], vocab, top_k=top_k)

        # pad so the matrix is rectangular
        terms = terms + [""] * (top_k - len(terms))
        scores = scores + [0.0] * (top_k - len(scores))

        top_words_matrix.append(terms)
        top_scores_matrix.append(scores)

    out_words = os.path.join(OUT_DIR, f"radiohead_tfidf_top_words_matrix_top{top_k}_mindf{min_df}.png")
    plot_word_matrix(
        names,
        top_words_matrix,
        out_words,
        title=f"Radiohead — Top {top_k} TF-IDF Words per Album (Stopwords Removed)",
    )
    print("Saved", out_words)

    if also_plot_scores:
        out_scores = os.path.join(OUT_DIR, f"radiohead_tfidf_top_scores_heatmap_top{top_k}_mindf{min_df}.png")
        plot_score_heatmap(
            names,
            top_scores_matrix,
            out_scores,
            title=f"Radiohead — TF-IDF Scores for Top {top_k} Words (by Rank)",
        )
        print("Saved", out_scores)


if __name__ == "__main__":
    main(top_k=10, min_df=2, also_plot_scores=True)