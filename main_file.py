
import cv2
import numpy as np
from ultralytics import YOLO
import math
import time  # Import time module for FPS calculation

# Start webcam
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

# Load model
model = YOLO("yolo-Weights/yolov8n.pt")

# Object classes
classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
              "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
              "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
              "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
              "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
              "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
              "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
              "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
              "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush"]

def create_kalman_filter():
    kalman = cv2.KalmanFilter(4, 2)
    kalman.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    kalman.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
    kalman.processNoiseCov = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32) * 0.03
    kalman.measurementNoiseCov = np.array([[1, 0], [0, 1]], np.float32) * 1e-1
    kalman.errorCovPost = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32) * 1
    return kalman

# Tracking variables
tracks = []
track_id = 0

# Evaluation variables
total_frames = 0
true_positives = 0
false_positives = 0
false_negatives = 0

# Initialize FPS calculation
frame_count = 0
start_time = time.time()
fps = 0  # Initialize fps variable

while True:
    success, img = cap.read()
    if not success:
        break

    total_frames += 1

    results = model(img, stream=True)

    detections = []
    for r in results:
        boxes = r.boxes
        for box in boxes:
            # Bounding box
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # Confidence
            confidence = math.ceil((box.conf[0] * 100)) / 100

            # Class name
            cls = int(box.cls[0])

            detections.append((x1, y1, x2, y2, confidence, cls))

            # Draw bounding box
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 3)
            org = [x1, y1]
            font = cv2.FONT_HERSHEY_SIMPLEX
            fontScale = 1
            color = (255, 0, 0)
            thickness = 2
            cv2.putText(img, classNames[cls], org, font, fontScale, color, thickness)

    # Track objects
    for (x1, y1, x2, y2, confidence, cls) in detections:
        measurement = np.array([[x1 + (x2 - x1) / 2], [y1 + (y2 - y1) / 2]], np.float32)

        track_exists = False
        for track in tracks:
            if track['id'] == cls:
                track['kalman'].correct(measurement)
                track['predicted'] = track['kalman'].predict()
                track_exists = True
                break

        if not track_exists:
            new_kalman = create_kalman_filter()
            new_track = {
                'id': cls,
                'kalman': new_kalman,
                'predicted': new_kalman.predict()
            }
            tracks.append(new_track)
            track_id += 1

        # Draw tracked object
        for track in tracks:
            predicted = track['predicted']
            x, y = int(predicted[0]), int(predicted[1])
            cv2.circle(img, (x, y), 5, (0, 255, 0), -1)

    # Update evaluation metrics
    frame_true_positives = 0
    frame_false_positives = 0

    for (x1, y1, x2, y2, confidence, cls) in detections:
        if confidence > 0.5:  # Assuming 0.5 as the confidence threshold
            frame_true_positives += 1
        else:
            frame_false_positives += 1

    frame_false_negatives = len(tracks) - frame_true_positives  # Assuming all tracked objects are ground truth

    true_positives += frame_true_positives
    false_positives += frame_false_positives
    false_negatives += frame_false_negatives

    # Calculate precision for this frame
    precision = frame_true_positives / (frame_true_positives + frame_false_positives) if (frame_true_positives + frame_false_positives) > 0 else 0
    print(f"Frame {total_frames}: Precision: {precision}")

    # Measure FPS
    frame_count += 1
    if frame_count % 10 == 0:  # Calculate FPS every 10 frames
        end_time = time.time()
        fps = frame_count / (end_time - start_time)
        print(f"FPS: {fps:.2f}")
        frame_count = 0
        start_time = end_time

    # Draw FPS on the frame
    cv2.putText(img, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Show image
    cv2.imshow("Image", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Calculate overall precision, recall
overall_precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0

print(f"Overall Precision: {overall_precision}")
print(f"Overall Recall: {recall}")
print(f"Average FPS: {fps:.2f}")

# Precision: Precision is a measure of the accuracy of the positive predictions made by a model.
# Recall: Recall measures the ability of a model to identify all relevant instances.
# FPS: FPS is a measure of how many frames (images) a system can process per second.

# Low Recall:
# Focuses on precise detection, reducing false positives.
# Suitable when minimizing false alarms is crucial (e.g., medical imaging, autonomous driving).
