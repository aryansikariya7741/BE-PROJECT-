import torch
import torch.nn as nn
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torchvision import models, transforms
from ultralytics import YOLO

# ----- CSRNet Model -----
class CSRNet(nn.Module):
    def __init__(self):
        super(CSRNet, self).__init__()
        vgg = models.vgg16(pretrained=True)
        self.frontend = nn.Sequential(*list(vgg.features.children())[:23])
        self.backend = nn.Sequential(
            nn.Conv2d(512, 512, 3, dilation=2, padding=2), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, dilation=2, padding=2), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, dilation=2, padding=2), nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, 3, dilation=2, padding=2), nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, dilation=2, padding=2), nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, dilation=2, padding=2), nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1)
        )

    def forward(self, x):
        x = self.frontend(x)
        x = self.backend(x)
        return x

# ----- Preprocessing -----
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def estimate_density(frame, model):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (512, 512))
    tensor = transform(img).unsqueeze(0)

    with torch.no_grad():
        density_map = model(tensor).cpu().numpy()[0, 0]

    density_map = density_map / np.max(density_map + 1e-6)  # normalize
    count = density_map.sum()
    return density_map, count

def run_combined(video_source=0):
    # Load models
    yolo_model = YOLO("yolov8n.pt")
    csrnet_model = CSRNet()
    csrnet_model.eval()

    cap = cv2.VideoCapture(video_source)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # YOLO detection
        results = yolo_model(frame, conf=0.5)
        yolo_count = len(results[0].boxes)  # number of detections
        annotated_frame = results[0].plot()

        # CSRNet density
        density_map, csrnet_count = estimate_density(frame, csrnet_model)

        # Resize density map to match frame
        density_map_resized = cv2.resize(density_map, (frame.shape[1], frame.shape[0]))
        heatmap = cv2.applyColorMap((density_map_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)

        # Overlay heatmap on YOLO frame
        overlay = cv2.addWeighted(annotated_frame, 0.6, heatmap, 0.4, 0)

        # Show counts
        cv2.putText(overlay, f"YOLO Count: {yolo_count}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(overlay, f"CSRNet Count: {int(csrnet_count)}", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("SurakshaNetra - Detection + Density", overlay)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_combined(0)  # webcam or replace with video file
