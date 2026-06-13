import shutil, yaml
from pathlib import Path

def train_model(epochs=100, model_path="yolov8s.pt", data_yaml="bracelet_data/dataset.yaml",
                batch=8, imgsz=640, patience=20):
    dpath = Path(data_yaml)
    if not dpath.exists():
        print(f"数据集配置 {dpath} 不存在")
        return

    from ultralytics import YOLO
    model = YOLO(model_path)
    results = model.train(
        data=str(dpath),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device="cpu",
        workers=0,
        amp=False,
        patience=patience,
        lr0=0.005,
    )

    # copy best model
    for i in range(30):
        bp = Path(f"runs/detect/train{i}/weights/best.pt") if i > 0 else Path("runs/detect/train/weights/best.pt")
        if bp.exists():
            shutil.copy(str(bp), "best_bracelet.pt")
            print(f"模型已保存: best_bracelet.pt")
            return bp
    print("未找到训练结果")
    return None

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    train_model(epochs=args.epochs)
