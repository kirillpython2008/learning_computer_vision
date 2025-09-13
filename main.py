import cv2
import mediapipe as mp
from ultralytics import YOLO
import numpy as np


def add_mask(classes: np.ndarray, masks: np.ndarray) -> None:
    # add mask on copy_image

    for class_id, mask in zip(classes, masks):
        color = colors[int(class_id) % len(colors)]

        mask = cv2.resize(mask, (width, height))
        copy_image[mask > 0] = color


def add_text(boxes_numpy: np.ndarray, image: np.ndarray) -> None:
    # add text on masks

    for box in boxes_numpy:
        cls = names[int(box.cls[0])]
        x1, y1, x2, y2 = box.xyxy[0]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        cv2.putText(image, cls, (x1, y1), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 0), 1)


model = YOLO("yolov8n-seg.pt")

model.to("cuda:0")

colors = [(255, 0, 0),
          (0, 255, 0),
          (0, 0, 255)]

capture = cv2.VideoCapture("Езда_на_машине,_#шум_Успокаивает_Москва_Обычные_районы_#moscow.mp4")

while True:
    success, image = capture.read()

    if not success or cv2.waitKey(1) == ord("q"):
        break

    height, width = image.shape[:2]
    prop = width / height if height > width else height / width

    image = cv2.resize(image, (640, int(height * prop)))
    copy_image = image.copy()
    height, width = image.shape[:2]

    results = model(image)[0]
    names = results.names

    masks = results.masks
    boxes = results.boxes
    classes = results.boxes.cls.cpu().numpy()

    # if masks is not None
    if masks:
        masks_numpy = results.masks.data.cpu().numpy()
        add_mask(classes, masks_numpy)

    # if boxes is not None
    if boxes:
        boxes_numpy = results.boxes
        add_text(boxes_numpy, copy_image)

    image = cv2.addWeighted(image, 0.5, copy_image, 0.5, 0)

    cv2.imshow("Window", image)

capture.release()
cv2.destroyAllWindows()
