import json, yaml
from pathlib import Path

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except:
    HAS_MPL = False

def generate_report(model_path="best_bracelet.pt", image_dir="bracelet_frames",
                    output_dir="reports", class_name="bracelet"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    report = {
        "class_name": class_name,
        "model": model_path,
        "dataset_summary": {},
        "training_history": {},
        "label_quality": {},
    }

    # dataset stats
    frame_dir = Path(image_dir)
    imgs = list(frame_dir.glob("*.jpg"))
    labels = list(frame_dir.glob("*.json"))
    report["dataset_summary"] = {
        "images": len(imgs),
        "labeled": len(labels),
        "unlabeled": len(imgs) - len(labels),
    }

    # risk report
    risk_path = frame_dir / "_risk_report.json"
    if risk_path.exists():
        report["label_quality"] = json.loads(risk_path.read_text())

    # training results
    train_dirs = sorted(Path("runs/detect").glob("train*"))
    if train_dirs:
        last = train_dirs[-1]
        results_csv = last / "results.csv"
        if results_csv.exists():
            lines = results_csv.read_text().strip().split("\n")
            if len(lines) > 1:
                headers = lines[0].split(",")
                data = [dict(zip(headers, r.split(","))) for r in lines[1:]]
                report["training_history"] = {
                    "epochs": len(data),
                    "final_metrics": data[-1] if data else {},
                    "best_metrics": max(data, key=lambda x: float(x.get("metrics/mAP50(B)", 0))) if data else {},
                }
                if len(data) > 1:
                    _plot_training(data, headers, out)

    # detection stats
    detect_log = Path("_detect_stats.json")
    if detect_log.exists():
        report["detection_history"] = json.loads(detect_log.read_text())

    report_path = out / "report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    _print_report(report)
    return report

def _plot_training(data, headers, out):
    if not HAS_MPL: return
    metrics = ["train/box_loss", "train/cls_loss", "train/dfl_loss", "metrics/mAP50(B)"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    for ax, m in zip(axes, metrics):
        if m in headers:
            vals = [float(d[m]) for d in data]
            ax.plot(vals)
            ax.set_title(m)
            ax.set_xlabel("epoch")
    plt.tight_layout()
    plt.savefig(str(out / "training_curve.png"), dpi=150)
    plt.close()

    # label quality scatter
    risk_path = Path("bracelet_frames/_risk_report.json")
    if risk_path.exists():
        try:
            items = json.loads(risk_path.read_text()).get("items", [])
            if items:
                risks = [r["risk"] for r in items]
                ratios = [float(r.get("ratio", 0)) for r in items]
                plt.figure(figsize=(8, 5))
                plt.scatter(ratios, risks, alpha=0.6)
                plt.xlabel("bbox面积比")
                plt.ylabel("风险分数")
                plt.title("标注质量分布")
                plt.savefig(str(out / "quality_dist.png"), dpi=150)
                plt.close()
        except: pass

def _print_report(report):
    ds = report["dataset_summary"]
    print(f"=== 数据集报表 ===")
    print(f"  图片: {ds['images']}, 已标: {ds['labeled']}, 未标: {ds['unlabeled']}")
    lq = report.get("label_quality", {})
    if lq:
        print(f"  高风险标注: {lq.get('risky', 0)}")
    th = report.get("training_history", {})
    if th:
        bm = th.get("best_metrics", {})
        if bm:
            print(f"  最佳 mAP50: {bm.get('metrics/mAP50(B)', 'N/A')}")
        print(f"  训练轮数: {th.get('epochs', 0)}")
    dh = report.get("detection_history", {})
    if dh:
        print(f"  检测历史: {len(dh.get('sessions', []))} 次会话")
    print(f"  报表保存: reports/")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="best_bracelet.pt")
    parser.add_argument("--image_dir", default="bracelet_frames")
    args = parser.parse_args()
    generate_report(args.model, args.image_dir)
