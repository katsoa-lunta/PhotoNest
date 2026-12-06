"""Render PhotoNest's README demo from synthetic fixtures only.

The face wall uses the real LocalFaceBackend, deterministic_cluster and
v_measure implementations. The search panel builds a temporary synthetic
library, indexes it with Indexer, and runs the actual search() function.
No real faces, photographs, GPS coordinates, network calls or model downloads
are involved. Pillow is needed only to compose the showcase image:

    python -m pip install Pillow
    python tools/make_demo_image.py
"""

from __future__ import annotations

import argparse
import string
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from photonest.backends import LocalFaceBackend  # noqa: E402
from photonest.cluster import deterministic_cluster, v_measure  # noqa: E402
from photonest.fixtures import (  # noqa: E402
    generate_faces,
    generate_photos,
    make_photo,
)
from photonest.pngio import read_png, to_gray, write_png  # noqa: E402
from photonest.scanner import Indexer  # noqa: E402
from photonest.search import search  # noqa: E402

FACE_DIR = ROOT / "tests" / "fixtures" / "faces"
WIDTH = 1600
BACKGROUND = "#0B1020"
PANEL = "#121B2E"
ROW = "#172238"
BORDER = "#293854"
TEXT = "#F4F7FC"
MUTED = "#9AAAC2"
ACCENTS = ("#72E6B1", "#77B9FF", "#C5A3FF", "#FF9E80", "#FFD166", "#65D8E8")


def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """Use a common sans font when available, with a portable Pillow fallback."""
    candidates = (
        ("arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf")
        if bold
        else ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf")
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def cluster_faces() -> tuple[list[list[Path]], float]:
    """Embed and cluster the checked-in synthetic identities with project code."""
    if not list(FACE_DIR.glob("face_id*.png")):
        generate_faces(FACE_DIR)
    paths = sorted(FACE_DIR.glob("face_id*.png"))
    if not paths:
        raise RuntimeError("No synthetic face fixtures were generated")

    backend = LocalFaceBackend()
    vectors = []
    identities = []
    for path in paths:
        rgb, _ = read_png(path)
        gray = to_gray(rgb)
        boxes = backend.detect(gray)
        if not boxes:
            raise RuntimeError(f"Local detector found no face in {path.name}")
        vectors.append(backend.embed(gray, boxes[0][:4]))
        identities.append(int(path.stem.split("_")[1].removeprefix("id")))

    predicted = deterministic_cluster(np.stack(vectors))
    score = float(v_measure(np.asarray(identities), predicted))
    groups: list[list[Path]] = []
    for label in sorted(set(predicted.tolist())):
        groups.append([path for i, path in enumerate(paths) if predicted[i] == label])
    return groups, score


def semantic_example() -> tuple[float, np.ndarray, list[tuple[float, str]]]:
    """Return an actual local-backend search hit for the query 'red landscape'."""
    with tempfile.TemporaryDirectory(prefix="photonest_demo_") as tmp:
        library = Path(tmp)
        generate_photos(library, per_category=1)

        # Reuse the project's synthetic sunset fixture and shift its hue to red.
        # This remains a generated colour-gradient scene, not a real photograph.
        sunset, exif_block = make_photo("sunset", seed=8675309)
        red = sunset.astype(np.float32)
        red[..., 0] = np.clip(red[..., 0] * 0.95 + 20, 0, 255)
        red[..., 1] *= 0.25
        red[..., 2] *= 0.30
        red_path = library / "red_landscape.png"
        write_png(red_path, red.astype(np.uint8), exif_block)

        Indexer(library).full_index()
        results = search(library, "red landscape", k=3)
        if not results or results[0][1]["path"] != red_path.name:
            raise RuntimeError("The synthetic red landscape was not the top search hit")
        top_score, top_record = results[0]
        top_rgb, _ = read_png(library / top_record["path"])
        ranking = [(score, record["path"]) for score, record in results]
        return float(top_score), top_rgb.copy(), ranking


def paste_rounded(
    canvas: Image.Image,
    image: Image.Image,
    xy: tuple[int, int],
    size: tuple[int, int],
    radius: int,
    border: str,
) -> None:
    fitted = ImageOps.fit(image, size, method=Image.Resampling.LANCZOS)
    mask = Image.new("L", size, 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), radius, fill=255)
    canvas.paste(fitted, xy, mask)
    draw = ImageDraw.Draw(canvas)
    x, y = xy
    draw.rounded_rectangle(
        (x, y, x + size[0] - 1, y + size[1] - 1),
        radius,
        outline=border,
        width=2,
    )


def render(
    output: Path,
    groups: list[list[Path]],
    score: float,
    search_score: float,
    search_rgb: np.ndarray,
    ranking: list[tuple[float, str]],
) -> None:
    row_height = 112
    panel_y = 190
    panel_height = 118 + len(groups) * row_height
    height = panel_y + panel_height + 80
    canvas = Image.new("RGB", (WIDTH, height), BACKGROUND)
    draw = ImageDraw.Draw(canvas)

    # Header: concise product promise plus a measured, reproducible quality metric.
    draw.text(
        (48, 38),
        "PHOTONEST  /  LOCAL INTELLIGENCE",
        font=font(17, True),
        fill=ACCENTS[0],
    )
    draw.text((48, 67), "Your photos. Your machine.", font=font(48, True), fill=TEXT)
    draw.text(
        (50, 130),
        "Deterministic face clustering and semantic search — with privacy built in.",
        font=font(22),
        fill=MUTED,
    )
    draw.rounded_rectangle(
        (1190, 42, 1552, 150), 20, fill=PANEL, outline=BORDER, width=2
    )
    draw.text((1216, 57), "MEASURED V-MEASURE", font=font(15, True), fill=MUTED)
    draw.text((1214, 80), f"{score:.3f}", font=font(43, True), fill=ACCENTS[0])
    draw.text((1370, 96), f"{sum(map(len, groups))} faces", font=font(17), fill=TEXT)

    # Main cards.
    draw.rounded_rectangle(
        (48, panel_y, 1048, panel_y + panel_height),
        24,
        fill=PANEL,
        outline=BORDER,
        width=2,
    )
    draw.rounded_rectangle(
        (1072, panel_y, 1552, panel_y + panel_height),
        24,
        fill=PANEL,
        outline=BORDER,
        width=2,
    )
    draw.text((76, panel_y + 24), "FACE CLUSTERS", font=font(19, True), fill=TEXT)
    draw.text(
        (280, panel_y + 27),
        "Conservative complete-linkage · one synthetic identity per row",
        font=font(17),
        fill=MUTED,
    )

    for index, group in enumerate(groups):
        y = panel_y + 78 + index * row_height
        accent = ACCENTS[index % len(ACCENTS)]
        letter = string.ascii_uppercase[index] if index < 26 else str(index + 1)
        draw.rounded_rectangle((70, y, 1026, y + 96), 17, fill=ROW)
        draw.rounded_rectangle((70, y, 76, y + 96), 3, fill=accent)
        draw.text((96, y + 19), f"Cluster {letter}", font=font(24, True), fill=TEXT)
        draw.text(
            (97, y + 55), f"{len(group)} synthetic faces", font=font(15), fill=MUTED
        )

        for member, path in enumerate(group):
            rgb, _ = read_png(path)
            thumb = Image.fromarray(rgb).convert("L")
            thumb = ImageOps.colorize(thumb, black="#10172A", white=accent)
            x = 286 + member * 122
            paste_rounded(canvas, thumb, (x, y + 8), (80, 80), 13, accent)
            draw.text(
                (x + 30, y + 63),
                f"{member + 1:02d}",
                font=font(12, True),
                fill="#FFFFFF",
            )
        draw.text((806, y + 25), "split-friendly", font=font(17, True), fill=accent)
        draw.text((806, y + 53), "merge only on purpose", font=font(14), fill=MUTED)

    # Semantic search card: the displayed thumbnail is the actual top result.
    draw.text((1100, panel_y + 24), "SEMANTIC SEARCH", font=font(19, True), fill=TEXT)
    draw.text((1100, panel_y + 63), "QUERY", font=font(13, True), fill=MUTED)
    draw.text(
        (1100, panel_y + 88), "“red landscape”", font=font(29, True), fill=ACCENTS[1]
    )
    paste_rounded(
        canvas,
        Image.fromarray(search_rgb),
        (1100, panel_y + 145),
        (424, 318),
        18,
        BORDER,
    )
    draw.text(
        (1100, panel_y + 480),
        "TOP MATCH  /  red_landscape.png",
        font=font(16, True),
        fill=TEXT,
    )
    draw.text(
        (1100, panel_y + 510),
        f"cosine similarity  {search_score:.3f}",
        font=font(20, True),
        fill=ACCENTS[0],
    )
    draw.text(
        (1100, panel_y + 552),
        "Indexed and ranked locally with PhotoNest's",
        font=font(16),
        fill=MUTED,
    )
    draw.text(
        (1100, panel_y + 577),
        "deterministic image/text vector backend.",
        font=font(16),
        fill=MUTED,
    )
    draw.line((1100, panel_y + 622, 1524, panel_y + 622), fill=BORDER, width=2)
    draw.text(
        (1100, panel_y + 645),
        "NO CLOUD  ·  NO UPLOADS  ·  NO TRACKING",
        font=font(14, True),
        fill=TEXT,
    )
    draw.text((1100, panel_y + 678), "Next results", font=font(13, True), fill=MUTED)
    next_names = "  /  ".join(name for _, name in ranking[1:3])
    draw.text((1100, panel_y + 703), next_names, font=font(13), fill=MUTED)

    draw.text(
        (50, height - 49),
        "100% synthetic fixtures · display-tinted face templates · "
        "no real faces, photos or GPS · reproducible via tools/make_demo_image.py",
        font=font(15),
        fill=MUTED,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, format="PNG", optimize=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "demo.png")
    args = parser.parse_args()

    groups, score = cluster_faces()
    search_score, search_rgb, ranking = semantic_example()
    render(args.output, groups, score, search_score, search_rgb, ranking)
    print(f"Wrote {args.output}")
    print(f"Clusters: {len(groups)}; V-measure: {score:.6f}")
    print(f"Top semantic hit: {ranking[0][1]} ({ranking[0][0]:.6f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
