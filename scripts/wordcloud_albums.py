# scripts/wordcloud_albums.py

import os
import matplotlib

# headless backend: save PNGs instead of opening windows
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from wordcloud import WordCloud  # noqa: E402

from analysis.loader import load_texts  # noqa: E402
from analysis.text_cleaning import tokenize, get_stopwords  # noqa: E402


# Folder with Radiohead album .txt files
ALBUM_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "data",
    "radiohead",
    "lyrics",
)

STOPWORDS = get_stopwords()


def build_wordcloud(text: str, out_path: str, title=None):
    """Generate and save a word cloud PNG for the given text."""
    # tokenize + remove stopwords using your existing pipeline
    tokens = [t for t in tokenize(text) if t not in STOPWORDS]

    # join back into a single string for WordCloud
    joined = " ".join(tokens)

    wc = WordCloud(
        width=1600,
        height=900,
        background_color="white",
        collocations=False,  # don't join bigrams like "radio head"
    ).generate(joined)

    plt.figure(figsize=(10, 6))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    albums = load_texts(ALBUM_DIR)

    # one word cloud per album
    for album_key, text in albums.items():
        pretty_title = album_key.replace("_", " ").title()
        filename = f"wordcloud_{album_key}.png"
        print(f"Building word cloud for {pretty_title} -> {filename}")
        build_wordcloud(text, filename, pretty_title)

    # optional: one big cloud for all Radiohead albums combined
    all_text = "\n".join(albums.values())
    print("Building combined Radiohead word cloud -> wordcloud_radiohead_all.png")
    build_wordcloud(all_text, "wordcloud_radiohead_all.png", "Radiohead – All Albums")


if __name__ == "__main__":
    main()
