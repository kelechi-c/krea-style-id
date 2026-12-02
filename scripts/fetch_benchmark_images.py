"""Download a small, reproducible content/style benchmark for Krea 2 style transfer.

Content photographs come from Unsplash's public image CDN. Style references are
public-domain artworks served by Wikimedia Commons. The downloader records the
source URL for every image and never fabricates missing files.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "benchmark_images"

IMAGES = {
    "content": {
        "fox": "https://images.unsplash.com/photo-1474511320723-9a56873867b5?w=1024&q=90",
        "dog": "https://images.unsplash.com/photo-1552053831-71594a27632d?w=1024&q=90",
        "portrait": "https://images.unsplash.com/photo-1500648767791-00dcc994a43e?w=1024&q=90",
        "mountains": "https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?w=1024&q=90",
        "city": "https://images.unsplash.com/photo-1477959858617-67f85cf4f1df?w=1024&q=90",
        "beach": "https://images.unsplash.com/photo-1507525428034-b723cf961d3e?w=1024&q=90",
    },
    "style": {
        "starry_night": "https://commons.wikimedia.org/wiki/Special:FilePath/Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg?width=1024",
        "great_wave": "https://commons.wikimedia.org/wiki/Special:FilePath/The_Great_Wave_off_Kanagawa.jpg?width=1024",
        "the_kiss": "https://commons.wikimedia.org/wiki/Special:FilePath/The_Kiss_-_Gustav_Klimt_-_Google_Cultural_Institute.jpg?width=1024",
        "the_scream": "https://commons.wikimedia.org/wiki/Special:FilePath/Edvard_Munch_-_The_Scream_-_Google_Art_Project.jpg?width=1024",
        "mondrian": "https://commons.wikimedia.org/wiki/Special:FilePath/Piet_Mondriaan,_1930_-_Mondrian_Composition_II_in_Red,_Blue,_and_Yellow.jpg?width=1024",
        "water_lilies": "https://commons.wikimedia.org/wiki/Special:FilePath/Claude_Monet_-_Water_Lilies_-_1906,_Ryerson.jpg?width=1024",
    },
}


def download(url: str, dest: Path) -> None:
    req = Request(url, headers={"User-Agent": "krea-style-id-research/0.1 (image benchmark)"})
    with urlopen(req, timeout=45) as response:
        data = response.read()
    dest.write_bytes(data)
    with Image.open(dest) as im:
        im.verify()
    with Image.open(dest) as im:
        if im.width < 256 or im.height < 256:
            raise ValueError(f"Downloaded image too small: {im.size}")


def main() -> None:
    manifest = []
    for group, items in IMAGES.items():
        (OUT / group).mkdir(parents=True, exist_ok=True)
        for name, url in items.items():
            dest = OUT / group / f"{name}.jpg"
            if dest.exists():
                try:
                    with Image.open(dest) as im:
                        im.verify()
                    print(f"exists {dest}")
                    manifest.append({"group": group, "name": name, "url": url, "path": str(dest.relative_to(ROOT))})
                    continue
                except Exception:
                    dest.unlink()
            try:
                download(url, dest)
                print(f"downloaded {dest}")
                manifest.append({"group": group, "name": name, "url": url, "path": str(dest.relative_to(ROOT))})
            except Exception as exc:
                print(f"FAILED {group}/{name}: {type(exc).__name__}: {exc}")
            time.sleep(0.2)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"manifest: {len(manifest)} images")


if __name__ == "__main__":
    main()
