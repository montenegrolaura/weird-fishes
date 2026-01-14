import os
import csv
import math
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analysis.loader import load_texts  # noqa: E402
from analysis.emotions import emotion_distribution, EMOTIONS  # noqa: E402


THIS_DIR = os.path.dirname(__file__)
DATA_ROOT = os.path.join(THIS_DIR, "..", "data")
OUTPUT_ROOT = os.path.join(THIS_DIR, "..", "outputs")


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def pretty(s: str) -> str:
    return s.replace("_", " ").title()


def plot_radar(scores, title, out_path):
    labels = list(scores.keys())
    values = [scores[k] for k in labels]

    # close the loop
    values = values + values[:1]
    angles = [i / float(len(labels)) * 2 * math.pi for i in range(len(labels))]
    angles = angles + angles[:1]

    plt.figure(figsize=(6, 6))
    ax = plt.subplot(111, polar=True)
    ax.plot(angles, values)
    ax.fill(angles, values, alpha=0.25)
    ax.set_thetagrids([a * 180 / math.pi for a in angles[:-1]], labels)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    # Change this to "taylor_swift" or "bon_iver" whenever you want
    artist = "radiohead"

    lyrics_dir = os.path.join(DATA_ROOT, artist, "lyrics")
    out_dir = os.path.join(OUTPUT_ROOT, f"{artist}_emotions")
    ensure_dir(out_dir)

    albums = load_texts(lyrics_dir)
    if not albums:
        print("No albums found in:", lyrics_dir)
        return

    # Compute emotion distributions
    rows = []
    for album_key, text in albums.items():
        scores = emotion_distribution(text)
        row = {"album": album_key}
        row.update(scores)
        rows.append(row)

        # radar per album
        radar_path = os.path.join(out_dir, f"radar_{album_key}.png")
        plot_radar(scores, pretty(album_key), radar_path)
        print("Saved", radar_path)

    # Write CSV
    csv_path = os.path.join(out_dir, "album_emotions.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["album"] + EMOTIONS)
        writer.writeheader()
        for r in sorted(rows, key=lambda x: x["album"]):
            writer.writerow(r)
    print("Saved", csv_path)

    # Grouped bar chart (all albums)
    album_keys = [r["album"] for r in sorted(rows, key=lambda x: x["album"])]
    x = list(range(len(album_keys)))

    # one figure per emotion (keeps it readable)
    for emotion in EMOTIONS:
        values = [r[emotion] for r in sorted(rows, key=lambda x: x["album"])]

        plt.figure(figsize=(10, 5))
        plt.bar([pretty(a) for a in album_keys], values)
        plt.ylabel("Proportion of emotion words")
        plt.title(f"{pretty(artist)} – {emotion.title()} (NRC)")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        out_path = os.path.join(out_dir, f"bar_{emotion}.png")
        plt.savefig(out_path, dpi=200)
        plt.close()
        print("Saved", out_path)

    # Also save a single “stacked” view (optional)
    # (This can get crowded; still useful.)
    plt.figure(figsize=(12, 6))
    bottoms = [0.0] * len(album_keys)
    for emotion in EMOTIONS:
        vals = [r[emotion] for r in sorted(rows, key=lambda x: x["album"])]
        plt.bar([pretty(a) for a in album_keys], vals, bottom=bottoms, label=emotion)
        bottoms = [b + v for b, v in zip(bottoms, vals)]

    plt.ylabel("Proportion of emotion words")
    plt.title(f"{pretty(artist)} – Emotion Distribution by Album (Stacked, NRC)")
    plt.xticks(rotation=45, ha="right")
    plt.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    stacked_path = os.path.join(out_dir, "stacked_emotions.png")
    plt.savefig(stacked_path, dpi=200)
    plt.close()
    print("Saved", stacked_path)


if __name__ == "__main__":
    main()