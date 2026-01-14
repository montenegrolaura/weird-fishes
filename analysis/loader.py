import os


def load_texts(folder_path):
    """
    Load all .txt files in a folder into a dict: {name: text}.
    Here 'name' will be the album name (filename without .txt).
    """
    result = {}
    for fname in os.listdir(folder_path):
        if fname.lower().endswith(".txt"):
            path = os.path.join(folder_path, fname)
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            name = os.path.splitext(fname)[0]
            result[name] = text
    return result
