import os
from sklearn.feature_extraction.text import TfidfVectorizer

from analysis.loader import load_texts
from analysis.text_cleaning import tokenize, get_stopwords

ALBUM_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "data",
    "radiohead",
    "lyrics"
)

STOPWORDS = get_stopwords()


def tokenizer_no_stops(text):
    """
    Tokenizer that removes stopwords AND preserves contractions.
    Reuses your regex-based tokenize() from text_cleaning.py.
    """
    tokens = tokenize(text)
    tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def main():
    albums = load_texts(ALBUM_DIR)
    names = list(albums.keys())
    corpus = [albums[name] for name in names]

    vectorizer = TfidfVectorizer(
        tokenizer=tokenizer_no_stops,
        lowercase=True,
        token_pattern=None,  # because we supply tokenizer
        min_df=2             # ignore words that appear only once overall
    )
    X = vectorizer.fit_transform(corpus)
    vocab = vectorizer.get_feature_names_out()

    def top_terms_for_album(idx, top_k=15):
        row = X[idx].toarray().ravel()
        top_indices = row.argsort()[::-1][:top_k]
        return [(vocab[i], row[i]) for i in top_indices]

    for i, name in enumerate(names):
        print(f"\n=== Top TF-IDF terms for {name} ===")
        for term, score in top_terms_for_album(i):
            print(f"{term:20} {score:.3f}")


if __name__ == "__main__":
    main()
