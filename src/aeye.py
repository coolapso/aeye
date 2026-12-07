#!/bin/python

import os
import time

import cv2
import numpy as np
import tensorflow as tf
from prometheus_client import Gauge, start_http_server
from tensorflow.keras.applications import mobilenet_v2, efficientnet

os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;udp'
c = Gauge(
    "aeye_detection_confidence", "The prediction confidence for a detected class", ["class_name"]
)
stream_up = Gauge("aeye_stream_up", "1 while frames are being read, 0 while (re)connecting")

# A lost stream is reopened after a delay that doubles on every failed attempt,
# up to the maximum. After a stream ran longer than the maximum, the delay starts
# again from the minimum.
RECONNECT_MIN_DELAY = 5
RECONNECT_MAX_DELAY = 60


class Settings:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(Settings, cls).__new__(cls)
        return cls._instance

    def __init__(
        self,
        video_source: str = "",
        model: tf.keras.Model = None,  # type: ignore
        ui: bool = False,
        mode: str = "default",
        confidence_threshold: float = 0.75,
        class_labels: list = [],
        read_all_frames: bool = False,
        base_model_name: str = "efficientnet",
    ):
        if hasattr(self, "initialized") and self.initialized:
            return

        self.video_source = video_source
        self.model = model
        self.ui = ui
        self.mode = mode
        self.confidence_threshold = confidence_threshold
        self.read_all_frames = read_all_frames
        self.base_model_name = base_model_name
        self.initialized = True


def preprocess_frame(frame):
    frame = cv2.resize(frame, (128, 128))
    frame = np.expand_dims(frame, axis=0)  # Add batch dimension
    if settings.base_model_name == "mobilenet":
        frame = mobilenet_v2.preprocess_input(frame)
    elif settings.base_model_name == "efficientnet":
        frame = efficientnet.preprocess_input(frame)
    else:
        frame = frame.astype("float32") / 255.0  # Normalize for custom model
    return frame


def set_ui() -> bool:
    session = os.getenv("XDG_SESSION_TYPE")
    if session in ["x11", "wayland"]:
        return True

    if session == "tty":
        print("running on terminal session, not showing ui")

    return False


def detect(cap: cv2.VideoCapture, settings: Settings) -> bool:
    """Run the model on the capture until it ends. Returns True if the user quit."""
    model = settings.model
    last_processed = time.time()
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_count = 0
    rtsp = True
    if "rtsp" not in settings.video_source:
        rtsp = False

    while cap.isOpened():
        # Process one frame per second to handle the feed in real time and prevent
        # TensorFlow from buffering frames, which can skew metrics between the metric
        # time and the actual frame timestamp. Use cap.grab() as it's less resource
        # intensive than cap.read().
        if rtsp and not settings.read_all_frames:
            if not time.time() - last_processed > 1:
                if not cap.grab():
                    print("End of stream or failed to grab frame.")
                    return False
                continue

        if not rtsp and not settings.read_all_frames:
            if frame_count % fps != 0:
                if not cap.grab():
                    print("End of stream or failed to grab frame.")
                    return False
                frame_count += 1
                continue

        ready, frame = cap.read()
        if not ready:
            print("End of stream or failed to read frame.")
            return False

        processed_frame = preprocess_frame(frame)
        # model.predict() sets up a new prediction loop on every call: called once per
        # frame, memory grew ~1 KiB a call (~60 MiB a day). predict_on_batch() stays
        # flat and is 4x faster for a single frame.
        batch_predictions = model.predict_on_batch(processed_frame)
        predictions = np.array(batch_predictions[0])

        for i, confidence in enumerate(predictions):
            class_name = settings.class_labels[i]
            c.labels(class_name=class_name).set(confidence)

        predicted_class_index = np.argmax(predictions)
        confidence = predictions[predicted_class_index]

        predicted_class_name = settings.class_labels[predicted_class_index]
        label = f"{predicted_class_name} ({confidence:.2f})"
        if settings.mode == "testing":
            print(label)

        if confidence >= settings.confidence_threshold:
            color = (0, 255, 0)  # Green
        elif confidence >= 0.5 and confidence < 0.75:
            color = (0, 255, 255)  # Yellow
        else:
            color = (0, 0, 255)  # Red

        if settings.ui:
            cv2.putText(frame, label, (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            cv2.imshow("aeye", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                return True

        last_processed = time.time()
        frame_count += 1

    return False


def init_settings() -> Settings:
    settings = Settings()

    video_source = os.getenv("VIDEO_SOURCE")
    if not video_source:
        print("Missing video source, please set the VIDEO_SOURCE env variable")
        exit(1)

    mode = os.getenv("MODE", "default")
    settings.mode = mode

    print(f"running in {settings.mode} mode")
    if mode in "testing":
        settings.ui = set_ui()

    settings.video_source = video_source
    model_name = os.getenv("MODEL_NAME")
    if not model_name:
        print("missing the model name")
        exit(1)

    model_path = os.path.join("models", str(model_name))
    settings.model = tf.keras.models.load_model(model_path)  # type: ignore

    base_model_name = os.getenv("BASE_MODEL_NAME")
    if base_model_name:
        settings.base_model_name = base_model_name

    class_labels_str = os.getenv("CLASS_LABELS")
    if not class_labels_str:
        print("Missing class labels, please set the CLASS_LABELS env variable (comma-separated)")
        exit(1)
    settings.class_labels = [label.strip() for label in class_labels_str.split(",")]
    print(f"Loaded class labels: {settings.class_labels}")

    try:
        threshold = os.getenv("CONFIDENCE_THRESHOLD")
        if threshold:
            settings.confidence_threshold = float(threshold)
    except ValueError:
        print(f"Invalid CONFIDENCE_THRESHOLD value. Using default: {settings.confidence_threshold}")

    mode = os.getenv("MODE")
    if mode is not None:
        settings.mode = mode

    read_all_frames = os.getenv("READ_ALL_FRAMES")
    if str(read_all_frames).lower() == "true":
        settings.read_all_frames = True

    return settings


def open_capture(source: str) -> cv2.VideoCapture | None:
    cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        return None

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FPS, 1)
    return cap


def main():
    print("✅ Model loaded successfully!")
    # Streams (rtsp://, https://...) are reopened when they drop; a video file
    # ends the program when it ends.
    is_stream = "://" in settings.video_source
    delay = RECONNECT_MIN_DELAY
    stream_up.set(0)

    while True:
        cap = open_capture(settings.video_source)
        if cap is None:
            if not is_stream:
                print("Could not open video source")
                exit(1)
            print(f"Could not open stream, retrying in {delay}s")
            time.sleep(delay)
            delay = min(delay * 2, RECONNECT_MAX_DELAY)
            continue

        stream_up.set(1)
        started = time.time()
        quit_requested = detect(cap, settings)
        cap.release()
        stream_up.set(0)
        # no confidence values while nothing is being watched
        c.clear()

        if quit_requested or not is_stream:
            break

        if time.time() - started > RECONNECT_MAX_DELAY:
            delay = RECONNECT_MIN_DELAY
        print(f"Stream lost, reconnecting in {delay}s")
        time.sleep(delay)
        delay = min(delay * 2, RECONNECT_MAX_DELAY)

    # Only a build of OpenCV with GUI support has windows to close; the headless
    # build in the container image raises an error here.
    if settings.ui:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    settings = init_settings()
    start_http_server(port=8000, addr="0.0.0.0")
    main()
