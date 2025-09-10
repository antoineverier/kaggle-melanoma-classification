import argparse
from pathlib import Path
import os
import cv2  # 4.8.1.78
from tqdm import tqdm

DEFAULT_SIZE = (512, 512)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch-resize segmentation images for Train/Test sets with safe I/O and OpenCV."
    )
    parser.add_argument(
        "--train-in", type=Path, default=Path("Train/Train_seg"),
        help="Input directory for train segmentation images. [default: Train/Train_seg]",
    )
    parser.add_argument(
        "--test-in", type=Path, default=Path("Test/Test_seg"),
        help="Input directory for test segmentation images. [default: Test/Test_seg]",
    )
    parser.add_argument(
        "--train-out", type=Path, default=Path("Train/Train_segresize"),
        help="Output directory for resized train images. [default: Train/Train_segresize]",
    )
    parser.add_argument(
        "--test-out", type=Path, default=Path("Test/Test_segresize"),
        help="Output directory for resized test images. [default: Test/Test_segresize]",
    )
    return parser.parse_args()


def extract_isic_number(filename: str) -> str:
    return filename.split("_")[2].split(".")[0]


def reshape_image(image_path: Path, output_dir: Path, shape=DEFAULT_SIZE):
    output_dir.mkdir(parents=True, exist_ok=True)
    im = cv2.imread(str(image_path))
    if im is None:
        print(f"Warning: Failed to read {image_path}")
        return
    im = cv2.resize(im, shape)
    id_isic = extract_isic_number(image_path.name)
    out_file = output_dir / f"ISIC_{id_isic}_segresize.png"
    cv2.imwrite(str(out_file), im)


def main():
    args = parse_args()

    # Process training images
    for image_file in tqdm(list(args.train_in.glob("*.png")) + list(args.train_in.glob("*.jpg"))):
        reshape_image(image_file, args.train_out)

    # Process test images
    for image_file in tqdm(list(args.test_in.glob("*.png")) + list(args.test_in.glob("*.jpg"))):
        reshape_image(image_file, args.test_out)


if __name__ == "__main__":
    main()
