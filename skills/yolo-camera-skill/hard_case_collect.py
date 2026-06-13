import cv2, json, time
from pathlib import Path
from ultralytics import YOLO

class HardCaseCollector:
    def __init__(self, model_path="best_bracelet.pt", output_dir="hard_cases",
                 conf_threshold=0.3, class_name="bracelet"):
        self.model = YOLO(model_path)
        self.out = Path(output_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.conf_threshold = conf_threshold
        self.class_name = class_name
        self.stats = {"total_frames": 0, "detections": 0, "hard_cases": 0}

    def process_frame(self, frame, timestamp=None):
        self.stats["total_frames"] += 1
        ts = timestamp or time.time()
        results = self.model(frame, conf=self.conf_threshold, verbose=False)
        boxes = results[0].boxes
        detected = boxes is not None and len(boxes) > 0

        if detected:
            self.stats["detections"] += 1
            for i in range(len(boxes)):
                conf = float(boxes.conf[i])
                if conf < self.conf_threshold + 0.15:
                    x1, y1, x2, y2 = map(int, boxes.xyxy[i].cpu().numpy())
                    fname = self.out / f"hard_{int(ts*1000)}_{conf:.2f}.jpg"
                    cv2.imwrite(str(fname), frame)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(frame, f"hard {conf:.2f}", (x1, y1-8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    self.stats["hard_cases"] += 1
        else:
            # no detection - save as hard case for review
            if self.stats["total_frames"] % 30 == 0:
                fname = self.out / f"miss_{int(ts*1000)}.jpg"
                cv2.imwrite(str(fname), frame)
                self.stats["hard_cases"] += 1

        return results

    def save_stats(self):
        log_path = self.out / "_stats.json"
        with open(log_path, 'w') as f:
            json.dump(self.stats, f, indent=2)
        print(f"Hard cases: {self.stats['hard_cases']}/{self.stats['total_frames']} frames")
        return self.stats
