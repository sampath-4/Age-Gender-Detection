"""Standalone Age & Gender Detection CLI (Image or Webcam)."""

import argparse
from pathlib import Path
import cv2
import imutils

MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
AGE_LIST = ["(0-2)", "(4-6)", "(8-12)", "(15-20)", "(25-32)", "(38-43)", "(48-53)", "(60-100)"]
GENDER_LIST = ["Male", "Female"]


def load_models(models_dir: Path):
    age_net = cv2.dnn.readNetFromCaffe(
        str(models_dir / "age_deploy.prototxt"),
        str(models_dir / "age_net.caffemodel"),
    )
    gender_net = cv2.dnn.readNetFromCaffe(
        str(models_dir / "gender_deploy.prototxt"),
        str(models_dir / "gender_net.caffemodel"),
    )
    face_proto = models_dir / "opencv_face_detector.pbtxt"
    face_model = models_dir / "opencv_face_detector_uint8.pb"
    if face_proto.exists() and face_model.exists():
        face_net = cv2.dnn.readNetFromTensorflow(str(face_model), str(face_proto))
        haar = None
    else:
        face_net = None
        haar = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    return face_net, haar, age_net, gender_net


def process_frame(frame, face_net, haar, age_net, gender_net, conf_threshold=0.6, padding=20):
    h, w = frame.shape[:2]
    boxes = []
    if face_net is not None:
        blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), [104, 117, 123], True, False)
        face_net.setInput(blob)
        detections = face_net.forward()
        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            if conf > conf_threshold:
                x1 = max(0, int(detections[0, 0, i, 3] * w))
                y1 = max(0, int(detections[0, 0, i, 4] * h))
                x2 = min(w - 1, int(detections[0, 0, i, 5] * w))
                y2 = min(h - 1, int(detections[0, 0, i, 6] * h))
                if x2 > x1 and y2 > y1:
                    boxes.append((x1, y1, x2, y2))
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for (x, y, bw, bh) in haar.detectMultiScale(gray, 1.1, 5, minSize=(30, 30)):
            boxes.append((x, y, x + bw, y + bh))

    for (x1, y1, x2, y2) in boxes:
        face = frame[max(0, y1 - padding):min(h - 1, y2 + padding),
                     max(0, x1 - padding):min(w - 1, x2 + padding)]
        blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)

        gender_net.setInput(blob)
        g_preds = gender_net.forward()[0]
        gender = GENDER_LIST[int(g_preds.argmax())]
        g_conf = float(g_preds.max())

        age_net.setInput(blob)
        a_preds = age_net.forward()[0]
        age = AGE_LIST[int(a_preds.argmax())]
        a_conf = float(a_preds.max())

        label = f"{gender} ({g_conf*100:.0f}%), {age} ({a_conf*100:.0f}%)"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 80), 2)
        y_text = y1 - 10 if y1 - 10 > 20 else y2 + 22
        cv2.putText(frame, label, (x1, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
    return frame


def main():
    parser = argparse.ArgumentParser(description="Age & Gender Detection using OpenCV DNN + Caffe CNNs")
    parser.add_argument("--input", type=str, default=None, help="Path to input image (omit for webcam)")
    parser.add_argument("--models", type=str, default="models", help="Directory containing pretrained model files")
    parser.add_argument("--output", type=str, default="outputs/annotated_result.jpg", help="Output image path")
    parser.add_argument("--conf", type=float, default=0.6, help="Face detection confidence threshold")
    args = parser.parse_args()

    face_net, haar, age_net, gender_net = load_models(Path(args.models))

    if args.input:
        img = cv2.imread(args.input)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {args.input}")
        if img.shape[1] > 900:
            img = imutils.resize(img, width=900)
        out = process_frame(img, face_net, haar, age_net, gender_net, conf_threshold=args.conf)
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), out)
        print(f"Saved annotated result to {out_path}")
    else:
        cap = cv2.VideoCapture(0)
        print("Press 'q' to quit webcam stream.")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = imutils.resize(frame, width=800)
            frame = process_frame(frame, face_net, haar, age_net, gender_net, conf_threshold=args.conf)
            cv2.imshow("Age & Gender Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
