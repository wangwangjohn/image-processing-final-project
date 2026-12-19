from pathlib import Path
from collections import Counter
import csv
import json
import time
import cv2
import numpy as np

# ==========================================
# 1. Configuration
# ==========================================

PROJECT_ROOT = Path(r"C:\SUNRGBD_Shading_Project")

ROOT = PROJECT_ROOT / "SUNRGBD_RGB"

OUTPUT_DIR = PROJECT_ROOT / "verification_results"

EXPECTED = 10335

EXTENSIONS = {".jpg", ".jpeg", ".png"}

SENSORS = ["kv1", "kv2", "realsense", "xtion"]

# True: Check whether each image can be decoded
# False: Count image files only
CHECK_IMAGE_READABLE = True


# ==========================================
# 2. Check image readability
# ==========================================

def check_image(path):

    try:
        data = np.fromfile(str(path), dtype=np.uint8)

        image = cv2.imdecode(
            data,
            cv2.IMREAD_COLOR
        )

        if image is None:
            return False, 0, 0

        height, width = image.shape[:2]

        return True, width, height

    except Exception:
        return False, 0, 0


# ==========================================
# 3. Identify sensor
# ==========================================

def get_sensor(path):

    parts = [
        p.lower()
        for p in path.relative_to(ROOT).parts
    ]

    for sensor in SENSORS:
        if sensor in parts:
            return sensor

    return "unknown"


# ==========================================
# 4. Main program
# ==========================================

def main():

    start_time = time.time()

    print("=" * 65)
    print("SUN RGB-D Dataset Verification")
    print("=" * 65)

    print(f"Dataset Path: {ROOT}")
    print(f"Expected Images: {EXPECTED:,}")

    if not ROOT.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {ROOT}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------
    # Scan RGB images
    # --------------------------------------

    print("\nScanning RGB images...")

    images = sorted([
        p for p in ROOT.rglob("*")
        if p.is_file()
        and p.parent.name.lower() == "image"
        and p.suffix.lower() in EXTENSIONS
    ])

    total = len(images)

    print(f"Found RGB Images: {total:,}")

    sensor_counts = Counter()
    valid_counts = Counter()

    valid_images = 0
    invalid_images = []

    records = []

    # --------------------------------------
    # Verify images
    # --------------------------------------

    print("\nChecking image files...")

    for i, path in enumerate(images, 1):

        sensor = get_sensor(path)

        sensor_counts[sensor] += 1

        width = 0
        height = 0

        if CHECK_IMAGE_READABLE:

            valid, width, height = check_image(path)

            if valid:
                status = "PASS"
                valid_images += 1
                valid_counts[sensor] += 1
            else:
                status = "FAIL"
                invalid_images.append(str(path))

        else:
            status = "NOT_CHECKED"

        records.append({
            "id": f"{i:05d}",
            "sensor": sensor,
            "filename": path.name,
            "relative_path": str(
                path.relative_to(ROOT)
            ),
            "width": width,
            "height": height,
            "file_size_bytes": path.stat().st_size,
            "status": status
        })

        if i % 100 == 0 or i == total:

            progress = i / total * 100

            elapsed = time.time() - start_time

            print(
                f"[{i:5d}/{total}] "
                f"{progress:6.2f}% | "
                f"Valid: {valid_images:,} | "
                f"Invalid: {len(invalid_images):,} | "
                f"Time: {elapsed:.1f}s",
                flush=True
            )

    # --------------------------------------
    # Display sensor statistics
    # --------------------------------------

    print("\n" + "=" * 65)
    print("RGB Image Count by Sensor")
    print("=" * 65)

    print(
        f"{'Sensor':15s}"
        f"{'Images':>12s}"
        f"{'Valid':>12s}"
        f"{'Invalid':>12s}"
    )

    print("-" * 65)

    sensor_names = SENSORS.copy()

    if "unknown" in sensor_counts:
        sensor_names.append("unknown")

    for sensor in sensor_names:

        count = sensor_counts[sensor]

        if CHECK_IMAGE_READABLE:
            valid = valid_counts[sensor]
            invalid = count - valid

            valid_text = f"{valid:,}"
            invalid_text = f"{invalid:,}"

        else:
            valid_text = "N/A"
            invalid_text = "N/A"

        print(
            f"{sensor:15s}"
            f"{count:12,d}"
            f"{valid_text:>12s}"
            f"{invalid_text:>12s}"
        )

    # --------------------------------------
    # Final summary
    # --------------------------------------

    difference = total - EXPECTED

    completeness = total / EXPECTED * 100

    elapsed = time.time() - start_time

    print("-" * 65)

    print(f"Total RGB Images : {total:,}")
    print(f"Expected Images  : {EXPECTED:,}")
    print(f"Difference       : {difference:,}")
    print(f"Completeness     : {completeness:.2f}%")

    if CHECK_IMAGE_READABLE:
        print(f"Valid Images     : {valid_images:,}")
        print(f"Invalid Images   : {len(invalid_images):,}")
    else:
        print("Image Readability: NOT CHECKED")

    print(f"Execution Time   : {elapsed:.2f} seconds")

    # --------------------------------------
    # Verification status
    # --------------------------------------

    if total != EXPECTED:

        result = "FAIL"

        print("\n[WARNING] RGB image count mismatch.")

    elif CHECK_IMAGE_READABLE and invalid_images:

        result = "FAIL"

        print("\n[WARNING] Damaged or unreadable images found.")

    elif not CHECK_IMAGE_READABLE:

        result = "COUNT_PASS"

        print("\n[PASS] Image count is correct.")
        print("[INFO] Image readability was not checked.")

    else:

        result = "PASS"

        print("\n[PASS] RGB image count is correct.")
        print("[PASS] All RGB images are readable.")
        print("[PASS] Dataset is ready for shading analysis.")

    # --------------------------------------
    # Save CSV report
    # --------------------------------------

    csv_path = OUTPUT_DIR / "rgb_image_inventory.csv"

    fieldnames = [
        "id",
        "sensor",
        "filename",
        "relative_path",
        "width",
        "height",
        "file_size_bytes",
        "status"
    ]

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(records)

    # --------------------------------------
    # Save JSON report
    # --------------------------------------

    summary = {
        "dataset_path": str(ROOT),
        "expected_images": EXPECTED,
        "total_rgb_images": total,
        "difference": difference,
        "completeness_percent": round(completeness, 2),
        "readability_checked": CHECK_IMAGE_READABLE,
        "valid_images": (
            valid_images
            if CHECK_IMAGE_READABLE else None
        ),
        "invalid_images": (
            len(invalid_images)
            if CHECK_IMAGE_READABLE else None
        ),
        "sensor_counts": {
            sensor: sensor_counts[sensor]
            for sensor in sensor_names
        },
        "execution_time_seconds": round(elapsed, 2),
        "verification_status": result
    }

    json_path = OUTPUT_DIR / "verification_summary.json"

    with json_path.open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4,
            ensure_ascii=False
        )

    # --------------------------------------
    # Save invalid image list
    # --------------------------------------

    invalid_path = OUTPUT_DIR / "invalid_images.txt"

    invalid_path.write_text(
        "\n".join(invalid_images),
        encoding="utf-8"
    )

    # --------------------------------------
    # Output information
    # --------------------------------------

    print("\nOutput Reports")
    print("-" * 65)

    print(csv_path)
    print(json_path)
    print(invalid_path)

    print("=" * 65)


if __name__ == "__main__":
    main()