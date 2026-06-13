#!/usr/bin/env python3
"""
一键 YOLO 数据闭环工具链
用法: python pipeline.py --mode full
"""
import sys, json, yaml, time
from pathlib import Path

SKILL_DIR = Path(__file__).parent
sys.path.insert(0, str(SKILL_DIR))

def stage(msg):
    print(f"\n{'='*60}")
    print(f"  [{time.strftime('%H:%M:%S')}] {msg}")
    print(f"{'='*60}")

def run():
    import argparse
    parser = argparse.ArgumentParser(description="YOLO 数据闭环工具链")
    parser.add_argument("--mode", choices=["capture", "label", "review", "train", "detect",
                                            "report", "full_quick", "full"],
                        default="full", help="运行模式")
    parser.add_argument("--class_name", default="bracelet", help="目标类别")
    parser.add_argument("--image_dir", default="bracelet_frames", help="图片目录")
    parser.add_argument("--duration", type=int, default=10, help="采集时长(秒)")
    parser.add_argument("--conf", type=float, default=0.3, help="检测置信度")
    parser.add_argument("--epochs", type=int, default=100, help="训练轮数")
    parser.add_argument("--api_key", default="sk-2c3b0ee1ee9d4615b95dd3169c4c861d")
    args = parser.parse_args()

    if args.mode == "capture":
        from capture_from_camera import main as cap_main
        sys.argv = ["capture", "--mode", "image", "--output_dir", args.image_dir,
                     "--duration", str(args.duration), "--save_interval", "5"]
        cap_main()

    elif args.mode == "label":
        stage("自动预标注 (Qwen-VL)")
        from qwen_label import label_images
        label_images(args.image_dir, args.api_key, args.class_name)

        stage("风险评分")
        from risk_scoring import score_all_labels
        score_all_labels(args.image_dir, args.class_name)

    elif args.mode == "review":
        stage("提示: 用 X-AnyLabeling 打开目录手动复核")
        print(f"  X-AnyLabeling 路径: F:\\software\\X-AnyLabeling-CPU.exe")
        print(f"  打开目录: {Path(args.image_dir).absolute()}")
        stage("难例归档准备")
        print(f"  高风险标注见: {Path(args.image_dir)/'_risk_report.json'}")

    elif args.mode == "train":
        stage("准备训练数据")
        from prepare_data import prepare_dataset
        prepared = prepare_dataset(args.image_dir, class_name=args.class_name)
        if prepared == 0:
            print("无标注数据，跳过训练")
            return

        stage(f"训练 YOLOv8s ({args.epochs} epochs)")
        from train import train_model
        train_model(epochs=args.epochs)

        stage("生成报表")
        from report import generate_report
        generate_report(model_path="best_bracelet.pt", image_dir=args.image_dir,
                        class_name=args.class_name)

    elif args.mode == "detect":
        stage("实时检测 (按 Q 退出)")
        from hard_case_collect import HardCaseCollector
        from ultralytics import YOLO
        import pygame, cv2, time

        model = YOLO("best_bracelet.pt")
        collector = HardCaseCollector(model_path="best_bracelet.pt",
                                       conf_threshold=args.conf,
                                       class_name=args.class_name)
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("无法打开摄像头"); return
        w, h = int(cap.get(3)), int(cap.get(4))
        pygame.init()
        screen = pygame.display.set_mode((w, h))
        pygame.display.set_caption(f"YOLO 检测 - 按Q退出 按空格标记难例")
        clock = pygame.time.Clock()
        running = True
        COLORS = [(0, 255, 0), (255, 0, 0), (0, 0, 255)]
        fps_counter = []
        while running:
            for e in pygame.event.get():
                if e.type == pygame.QUIT: running = False
                elif e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_q: running = False
            ret, frame = cap.read()
            if not ret: break
            t0 = time.time()
            results = collector.process_frame(frame, timestamp=t0)
            fps = 1 / (time.time() - t0)
            fps_counter.append(fps)
            boxes = results[0].boxes
            if boxes is not None:
                for i in range(len(boxes)):
                    conf = float(boxes.conf[i])
                    x1, y1, x2, y2 = map(int, boxes.xyxy[i].cpu().numpy())
                    cv2.rectangle(frame, (x1, y1), (x2, y2), COLORS[0], 2)
                    cv2.putText(frame, f"{conf:.2f}", (x1, y1-8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[0], 2)
            cv2.putText(frame, f"FPS: {np.mean(fps_counter[-30:]):.1f}" if len(fps_counter) > 0 else "FPS: --",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            cv2.putText(frame, f"Hard: {collector.stats['hard_cases']}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            surf = pygame.surfarray.make_surface(frame_rgb.swapaxes(0, 1))
            screen.blit(surf, (0, 0))
            pygame.display.flip()
            clock.tick(30)
        cap.release()
        pygame.quit()
        collector.save_stats()

    elif args.mode in ("full", "full_quick"):
        quick = args.mode == "full_quick"
        # 1. capture
        if not quick or not list(Path(args.image_dir).glob("*.jpg")):
            stage("1/5 采集")
            from capture_from_camera import main as cap_main
            sys.argv = ["capture", "--mode", "image", "--output_dir", args.image_dir,
                         "--duration", str(10 if quick else args.duration),
                         "--save_interval", "3"]
            cap_main()
        else:
            print(f"跳过采集 (已有 {len(list(Path(args.image_dir).glob('*.jpg')))} 张)")

        # 2. label
        unlabeled = [p for p in Path(args.image_dir).glob("*.jpg")
                     if not (Path(args.image_dir) / f"{p.stem}.json").exists()]
        if unlabeled:
            stage("2/5 自动标注")
            from qwen_label import label_images
            label_images(args.image_dir, args.api_key, args.class_name)

            stage("  风险评分")
            from risk_scoring import score_all_labels
            score_all_labels(args.image_dir, args.class_name)
        else:
            print("跳过标注 (全部已标)")

        # 3. review提示
        stage("3/5 人工复核提示")
        print(f"  高风险标注需手动修正:")
        risk_path = Path(args.image_dir) / "_risk_report.json"
        if risk_path.exists():
            risky = json.loads(risk_path.read_text()).get("risky", 0)
            print(f"  高风险: {risky} 条, 用 X-AnyLabeling 打开 {Path(args.image_dir).absolute()} 修正")

        # 4. train
        stage("4/5 训练")
        labeled = len(list(Path(args.image_dir).glob("*.json")))
        if labeled > 0:
            python_path = sys.executable
            import subprocess
            subprocess.run([python_path, str(SKILL_DIR / "prepare_data.py"),
                           "--image_dir", args.image_dir, "--class_name", args.class_name],
                          check=True)
            subprocess.run([python_path, "-m", "ultralytics", "detect", "train",
                           "model=yolov8s.pt", f"data={Path(args.image_dir).parent / 'bracelet_data/dataset.yaml'}",
                           f"epochs={args.epochs}", "imgsz=640", "device=cpu", "batch=8",
                           "patience=20"], check=True)
            # copy best
            for i in range(30):
                bp = Path(f"runs/detect/train{i}/weights/best.pt") if i > 0 else Path("runs/detect/train/weights/best.pt")
                if bp.exists():
                    import shutil
                    shutil.copy(str(bp), "best_bracelet.pt")
                    break
            stage("5/5 报表")
            from report import generate_report
            generate_report(model_path="best_bracelet.pt", image_dir=args.image_dir,
                            class_name=args.class_name)
        else:
            print("没有标注数据，跳过训练")

        print(f"\n{'='*60}")
        print(f"  全流程完成！运行检测: python pipeline.py --mode detect")
        print(f"{'='*60}")

if __name__ == "__main__":
    import numpy as np
    run()
