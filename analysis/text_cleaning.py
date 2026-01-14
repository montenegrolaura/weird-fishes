import re
from nltk.corpus import stopwords


def tokenize(text):
    """
    Tokenize while preserving contractions like "can't", "don't", "it's".
    """
    text = text.lower()
    # Words with internal apostrophes OR plain alphabetic words
    tokens = re.findall(r"[a-zA-Z]+(?:'[a-zA-Z]+)?", text)
    return tokens


def get_stopwords():
    base = set(stopwords.words("english"))
    extra = {"yeah", "oh", "ooh", "ah", "la", "mm", "mmm", "ah"}  # lyrical filler words
    return base.union(extra)
