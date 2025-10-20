import cv2
import numpy as np
import tensorflow as tf
import zipfile
import os
import time
import urllib.request


print("Downloading & loading MobileNet SSD (TFLite)...")

model_dir = os.path.expanduser("~/.keras/datasets")
os.makedirs(model_dir, exist_ok=True)
model_zip_path = os.path.join(model_dir, "coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip")
model_path = os.path.join(model_dir, "detect.tflite")

if not os.path.exists(model_path):
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/download.tensorflow.org/models/tflite/coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip",
        model_zip_path,
    )
    with zipfile.ZipFile(model_zip_path, "r") as zip_ref:
        zip_ref.extractall(model_dir)
    print("Model downloaded and extracted.")

interpreter = tf.lite.Interpreter(model_path=model_path)
interpreter.allocate_tensors()
print(f"Model loaded successfully ({model_path})")

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_shape = input_details[0]['shape']
print("Input size:", input_shape)

COCO_LABELS = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush"
]

CONF_THRESHOLD = 0.65
MIN_BOX_AREA = 0.02
PERSIST_FRAMES = 3

print("Running live person detection... Press 'q' to quit.")
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    image_resized = cv2.resize(frame, (300, 300))
    input_data = np.expand_dims(image_resized, axis=0)
    input_data = np.uint8(input_data)

    start = time.time()
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()

    boxes = interpreter.get_tensor(output_details[0]['index'])[0]
    classes = interpreter.get_tensor(output_details[1]['index'])[0].astype(int)
    scores = interpreter.get_tensor(output_details[2]['index'])[0]
    end = time.time()

    fps = 1 / (end - start)
    cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    for i in range(len(scores)):
        if scores[i] > 0.5:
            class_id = classes[i]
            if 0 <= class_id < len(COCO_LABELS):
                class_name = COCO_LABELS[class_id]
            else:
                class_name = f"ID {class_id}"
            if class_name == "person":
                ymin, xmin, ymax, xmax = boxes[i]
                (imH, imW, _) = frame.shape
                left, right, top, bottom = (xmin * imW, xmax * imW,
                                            ymin * imH, ymax * imH)
                cv2.rectangle(frame, (int(left), int(top)), (int(right), int(bottom)), (0, 255, 0), 2)
                cv2.putText(frame, f"{class_name}: {int(scores[i]*100)}%", (int(left), int(top)-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("TFLite Person Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
