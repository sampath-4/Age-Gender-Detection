"""Check for required OpenCV DNN / Caffe model files and print download instructions."""

from pathlib import Path

MODELS_DIR = Path("models")
REQUIRED = [
    "opencv_face_detector.pbtxt",
    "opencv_face_detector_uint8.pb",
    "age_deploy.prototxt",
    "age_net.caffemodel",
    "gender_deploy.prototxt",
    "gender_net.caffemodel",
]


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    missing = [name for name in REQUIRED if not (MODELS_DIR / name).exists()]
    if not missing:
        print("All 6 pretrained model files are present in ./models/!")
        return

    print("Missing model file(s) in ./models/:")
    for name in missing:
        print(f"  - {name}")
    print(
        "\nDownload the pretrained OpenCV/Caffe Age & Gender model pack from either:\n"
        "  1. https://github.com/smahesh29/Gender-and-Age-Detection (clone & copy the 6 files into ./models/)\n"
        "  2. https://github.com/Isfhan/age-gender-detection\n"
        "Then re-run this script to verify."
    )


if __name__ == "__main__":
    main()
