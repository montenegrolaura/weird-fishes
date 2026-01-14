import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analysis.loader import load_texts  # noqa: E402
from analysis.text_cleaning import tokenize  # noqa: E402


THIS_DIR = os.path.dirname(__file__)
DATA_ROOT = os.path.join(THIS_DIR, "..", "data")
OUTPUT_DIR = os.path.join(THIS_DIR, "..", "outputs", "wpm_comparison")


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def minutes(mm_ss: str) -> float:
    """Convert 'MM:SS' to minutes as a float."""
    mm, ss = mm_ss.split(":")
    return int(mm) + int(ss) / 60.0


ARTISTS = {
    "radiohead": {
        "durations_min": {
            "pablo_honey": minutes("42:11"),
            "ok_computer": minutes("53:21"),
            "kid_a": minutes("49:56"),
            "amnesiac": minutes("43:57"),
            "hail_to_the_thief": minutes("56:35"),
            "the_bends": minutes("48:33"),
            "in_rainbows": minutes("42:39"),
            "the_king_of_limbs": minutes("37:34"),
            "a_moon_shaped_pool": minutes("52:31"),
        }
    },
    "taylor_swift": {
        # Fill these in with your album filename keys -> "MM:SS"
        # Example:
        # "durations_min": {"folklore": minutes("63:29"), ...}
        "durations_min": {
            "debut": minutes("51:11"),
            "fearless": minutes("53:26"),
            "speak_now": minutes("67:28"),
            "red": minutes("64:18"),
            "1989": minutes("48:04"),
            "reputation": minutes("55:16"),
            "lover": minutes("61:48"),
            "folklore": minutes("63:17"),
            "evermore": minutes("60:14"),
            "midnights": minutes("44:38"),
            "ttpd": minutes("65:01"),
            "tloas": minutes("41:55"),
            
        }
    },
    "bon_iver": {
        # Fill these in with your album filename keys -> "MM:SS"
        "durations_min": {
            "22_a_million": minutes("34:09"),
            "bon_iver": minutes("39:21"),
            "for_emma": minutes("37:42"),
            "i,i": minutes("39:12"),
            "sable_fable": minutes("41:53"),
        }
    },
}


def wpm_for_album(text: str, duration_min: float) -> float:
    tokens = tokenize(text)
    return (len(tokens) / duration_min) if duration_min > 0 else 0.0


def main() -> None:
    ensure_dir(OUTPUT_DIR)

    per_album_rows = []  # (artist, album, wpm)
    totals = []          # (artist, total_wpm)

    for artist, cfg in ARTISTS.items():
        lyrics_dir = os.path.join(DATA_ROOT, artist, "lyrics")
        if not os.path.isdir(lyrics_dir):
            print(f"!! Skipping {artist}: missing {lyrics_dir}")
            continue

        albums = load_texts(lyrics_dir)
        if not albums:
            print(f"!! Skipping {artist}: no albums found")
            continue

        durations = cfg.get("durations_min", {})

        total_tokens = 0
        total_minutes = 0.0

        for album_key, text in albums.items():
            dur = durations.get(album_key)
            if not dur:
                # No duration => skip WPM for this album
                continue

            wpm = wpm_for_album(text, dur)
            per_album_rows.append((artist, album_key, wpm))

            total_tokens += len(tokenize(text))
            total_minutes += dur

        if total_minutes > 0:
            totals.append((artist, total_tokens / total_minutes))
        else:
            totals.append((artist, 0.0))

    # --- Plot 1: Total WPM per artist ---
    if totals:
        artist_labels = [a.replace("_", " ").title() for a, _ in totals]
        total_wpms = [v for _, v in totals]

        plt.figure()
        plt.bar(artist_labels, total_wpms)
        plt.ylabel("Words per minute")
        plt.title("Words per Minute (Total) by Artist")
        plt.tight_layout()
        out_path = os.path.join(OUTPUT_DIR, "wpm_total_by_artist.png")
        plt.savefig(out_path, dpi=200)
        plt.close()
        print("Saved", out_path)

    # --- Plot 2: Per-album WPM, grouped by artist (one chart per artist) ---
    # This stays readable even if artists have many albums.
    by_artist = {}
    for artist, album_key, wpm in per_album_rows:
        by_artist.setdefault(artist, []).append((album_key, wpm))

    for artist, rows in by_artist.items():
        # sort by album name; if you want chronology, reorder rows manually
        rows = sorted(rows, key=lambda x: x[0])

        titles = [k.replace("_", " ").title() for k, _ in rows]
        values = [v for _, v in rows]

        plt.figure()
        plt.bar(titles, values)
        plt.ylabel("Words per minute")
        plt.title(f"{artist.replace('_', ' ').title()} – Words per Minute by Album")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        out_path = os.path.join(OUTPUT_DIR, f"wpm_by_album_{artist}.png")
        plt.savefig(out_path, dpi=200)
        plt.close()
        print("Saved", out_path)

    # --- Optional: write a quick TSV summary you can open in Excel ---
    tsv_path = os.path.join(OUTPUT_DIR, "wpm_summary.tsv")
    with open(tsv_path, "w", encoding="utf-8") as f:
        f.write("artist\talbum\twpm\n")
        for artist, album, wpm in per_album_rows:
            f.write(f"{artist}\t{album}\t{wpm:.2f}\n")
        f.write("\nartist\ttotal_wpm\n")
        for artist, total_wpm in totals:
            f.write(f"{artist}\t{total_wpm:.2f}\n")
    print("Saved", tsv_path)

    if not per_album_rows:
        print(
            "No per-album WPM computed. Add durations for Taylor Swift / Bon Iver "
            "in ARTISTS['...']['durations_min'] using keys that match your filenames."
        )


if __name__ == "__main__":
    main()
