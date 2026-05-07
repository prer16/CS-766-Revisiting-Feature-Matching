from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def adjust_brightness(img: np.ndarray, factor: float) -> np.ndarray:
    out = img.astype(np.float32) * factor
    out = np.clip(out, 0, 255)
    return out.astype(np.uint8)


def gaussian_blur(img: np.ndarray, kernel: int) -> np.ndarray:
    return cv2.GaussianBlur(img, (kernel, kernel), sigmaX=0)


def jpeg_artifact(img: np.ndarray, quality: int) -> np.ndarray:
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"JPEG encode failed for quality={quality}")
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    if dec is None:
        raise RuntimeError(f"JPEG decode failed for quality={quality}")
    return dec


def find_pair_image(pair_dir: Path, image_prefix: str) -> Path:
    candidates = sorted(pair_dir.glob(f"{image_prefix}.*"))
    if not candidates:
        raise FileNotFoundError(f"Could not find {image_prefix}.* in {pair_dir}")
    return candidates[0]


def load_color_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return img


def save_image(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), img)
    if not ok:
        raise RuntimeError(f"Failed to write image: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate robustness-transformed dataset and corresponding pairs file."
    )
    parser.add_argument("--input_dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output_dir", type=Path, default=Path("data/transformed"))
    parser.add_argument("--pairs_output", type=Path, default=Path("data/transformed/pairs.txt"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]
    input_dir = (project_root / args.input_dir).resolve() if not args.input_dir.is_absolute() else args.input_dir
    output_dir = (project_root / args.output_dir).resolve() if not args.output_dir.is_absolute() else args.output_dir
    pairs_output = (
        (project_root / args.pairs_output).resolve() if not args.pairs_output.is_absolute() else args.pairs_output
    )

    if not input_dir.exists():
        raise FileNotFoundError(f"Input dir not found: {input_dir}")

    transforms = {
        "brightness_low": lambda im: adjust_brightness(im, 0.7),
        "brightness_high": lambda im: adjust_brightness(im, 1.3),
        "blur_5": lambda im: gaussian_blur(im, 5),
        "blur_9": lambda im: gaussian_blur(im, 9),
        "jpeg_30": lambda im: jpeg_artifact(im, 30),
        "jpeg_10": lambda im: jpeg_artifact(im, 10),
    }

    pair_dirs = sorted([p for p in input_dir.glob("pair_*") if p.is_dir()])
    if not pair_dirs:
        raise RuntimeError(f"No pair_* directories found in {input_dir}")

    pair_lines: list[str] = []
    for pair_dir in pair_dirs:
        img1_path = find_pair_image(pair_dir, "image1")
        img2_path = find_pair_image(pair_dir, "image2")

        img1 = load_color_image(img1_path)
        img2 = load_color_image(img2_path)

        for transform_name, transform_fn in transforms.items():
            out_pair_dir = output_dir / pair_dir.name / transform_name
            out_img1 = out_pair_dir / img1_path.name
            out_img2 = out_pair_dir / img2_path.name

            save_image(out_img1, transform_fn(img1))
            save_image(out_img2, transform_fn(img2))

            rel1 = out_img1.relative_to(output_dir).as_posix()
            rel2 = out_img2.relative_to(output_dir).as_posix()
            pair_lines.append(f"{rel1} {rel2}")

    pairs_output.parent.mkdir(parents=True, exist_ok=True)
    pairs_output.write_text("\n".join(pair_lines) + "\n", encoding="utf-8")

    print(f"Generated transformed dataset at: {output_dir}")
    print(f"Pairs file: {pairs_output}")
    print(f"Raw pairs: {len(pair_dirs)}")
    print(f"Transform variants per pair: {len(transforms)}")
    print(f"Total transformed pairs: {len(pair_lines)}")


if __name__ == "__main__":
    main()
