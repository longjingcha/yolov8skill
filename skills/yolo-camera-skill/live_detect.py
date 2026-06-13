import cv2, pygame, argparse, time, json
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from hard_case_collect import HardCaseCollector

COLORS = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0)]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="best_bracelet.pt")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.3)
    parser.add_argument("--topk", type=int, default=1)
    parser.add_argument("--collect_hard", action="store_true", help="收集难例")
    args = parser.parse_args()

    model = YOLO(args.model)
    collector = HardCaseCollector(model_path=args.model, conf_threshold=args.conf) if args.collect_hard else None
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("无法打开摄像头"); return
    w, h = int(cap.get(3)), int(cap.get(4))

    pygame.init()
    screen = pygame.display.set_mode((w, h))
    pygame.display.set_caption(f"YOLO 检测 - Q退出")
    clock = pygame.time.Clock()
    running = True
    fps_history = []
    stats_log = {"sessions": [], "current": {"frames": 0, "detections": 0, "avg_conf": []}}

    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT: running = False
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_q: running = False

        ret, frame = cap.read()
        if not ret: break
        t0 = time.time()

        results = model(frame, conf=args.conf, verbose=False)
        stats_log["current"]["frames"] += 1

        if collector:
            collector.process_frame(frame, timestamp=t0)

        fps = 1 / max(time.time() - t0, 0.001)
        fps_history.append(fps)

        boxes = results[0].boxes
        det_text = ""
        if boxes is not None:
            stats_log["current"]["detections"] += len(boxes)
            dets = []
            for i in range(len(boxes)):
                conf = float(boxes.conf[i])
                cls_id = int(boxes.cls[i])
                xyxy = boxes.xyxy[i].cpu().numpy()
                dets.append((conf, cls_id, xyxy))
                stats_log["current"]["avg_conf"].append(conf)
            dets.sort(reverse=True)
            for rank, (conf, cls_id, xyxy) in enumerate(dets[:args.topk]):
                x1, y1, x2, y2 = map(int, xyxy)
                color = COLORS[rank % len(COLORS)]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                label = f'{results[0].names[cls_id]} {conf:.2f}'
                cv2.putText(frame, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                det_text = label

        fps_display = np.mean(fps_history[-30:]) if fps_history else 0
        cv2.putText(frame, f"FPS:{fps_display:.0f} {det_text}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        surf = pygame.surfarray.make_surface(frame_rgb.swapaxes(0, 1))
        screen.blit(surf, (0, 0))
        pygame.display.flip()
        clock.tick(30)

    cap.release()
    pygame.quit()

    # save stats
    cs = stats_log["current"]
    avg_c = np.mean(cs["avg_conf"]) if cs["avg_conf"] else 0
    stats_log["current"]["avg_conf"] = round(avg_c, 3)
    log_path = Path("_detect_stats.json")
    prev = json.loads(log_path.read_text()) if log_path.exists() else {"sessions": []}
    prev["sessions"].append({"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                              "frames": cs["frames"], "detections": cs["detections"],
                              "avg_conf": avg_c, "fps": round(fps_display, 1)})
    with open(log_path, "w") as f:
        json.dump(prev, f, indent=2)

    if collector:
        collector.save_stats()
    print(f"检测结束: {cs['frames']} 帧, {cs['detections']} 次检测, 平均置信度 {avg_c:.2f}")

if __name__ == "__main__":
    main()
