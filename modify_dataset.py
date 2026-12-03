import random
from pathlib import Path
from PIL import Image, ImageOps

root = Path("data/kitti")
rng = random.Random(42)

for split in ("train", "val"):
    img_dir, lbl_dir = root / "images" / split, root / "labels" / split
    images = sorted(img_dir.glob("*.png"))

    # 1) 10 % entfernen
    removed = rng.sample(images, round(len(images) * 0.10))
    for img in removed:
        img.unlink()
        (lbl_dir / f"{img.stem}.txt").unlink(missing_ok=True)

    # 2) neue Bilder hinzufügen (gespiegelte Kopien, 5 %)
    remaining = sorted(set(images) - set(removed))
    for img in rng.sample(remaining, round(len(images) * 0.05)):
        with Image.open(img) as im:
            ImageOps.mirror(im).save(img_dir / f"flip_{img.name}")
        lbl = lbl_dir / f"{img.stem}.txt"
        if lbl.exists():
            lines = []
            for line in lbl.read_text().splitlines():
                c, x, y, w, h = line.split()
                lines.append(f"{c} {1 - float(x):.6f} {y} {w} {h}")
            (lbl_dir / f"flip_{img.stem}.txt").write_text("\n".join(lines))

    print(split, "entfernt:", len(removed), "| jetzt:", len(list(img_dir.glob("*.png"))))