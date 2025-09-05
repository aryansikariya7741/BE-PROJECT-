from ultralytics import YOLO
import cv2

def run_detection(video_source=0):
    # Load YOLOv8 pre-trained model
    model = YOLO("yolov8n.pt")  # 'n' = nano version for speed

    # Open video (0 = webcam, or "video.mp4")
    cap = cv2.VideoCapture(video_source)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Run YOLO inference
        results = model(frame, conf=0.5)

        # Annotated frame
        annotated_frame = results[0].plot()

        cv2.imshow("SurakshaNetra - Detection", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_detection(0)  # default: webcam
