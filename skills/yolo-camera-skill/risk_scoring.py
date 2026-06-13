import json, yaml
from pathlib import Path

def load_config(config_path="configs.yaml"):
    cfg = yaml.safe_load(Path(config_path).read_text()) if Path(config_path).exists() else {}
    return cfg.get("risk_scoring", {})

def score_all_labels(image_dir, class_name="bracelet", config_path="configs.yaml"):
    policy = load_config(config_path)
    frame_dir = Path(image_dir)
    results = []

    for jpath in sorted(frame_dir.glob('*.json')):
        with open(jpath) as f:
            data = json.load(f)
        img_path = frame_dir / data["imagePath"]
        h, w = data["imageHeight"], data["imageWidth"]

        for s in data.get("shapes", []):
            pts = s["points"]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x1, y1 = min(xs), min(ys)
            x2, y2 = max(xs), max(ys)
            bw, bh = x2 - x1, y2 - y1
            area = bw * bh
            img_area = h * w
            ratio = area / img_area

            risk = 0.0
            details = {}
            if ratio < 0.005:
                risk += policy.get("small_object_weight", 0.2) * 1.0
                details["小目标"] = f"占比{ratio:.4f}"
            if ratio > 0.8:
                risk += 0.3
                details["占比过大"] = f"{ratio:.2f}"
            aspect = bw / bh if bw > bh else bh / bw
            if aspect > 5:
                risk += policy.get("occlusion_weight", 0.2) * 0.5
                details["长宽比异常"] = f"{aspect:.1f}"
            if bw < 30 or bh < 30:
                risk += policy.get("small_object_weight", 0.2) * 0.5
                details["像素过小"] = f"{bw}x{bh}"
            conf_weight = policy.get("low_confidence_weight", 0.3)
            if risk > 0:
                risk += conf_weight * 0.2

            label_file = jpath.with_suffix(".txt")
            has_label = label_file.exists()
            results.append({
                "image": data["imagePath"],
                "bbox": [x1, y1, x2, y2],
                "size": f"{bw}x{bh}",
                "ratio": f"{ratio:.4f}",
                "risk": round(risk, 3),
                "details": details,
                "labeled": has_label,
            })

    risky = [r for r in results if r["risk"] > 0.3]
    safe = [r for r in results if r["risk"] <= 0.3]

    summary = {
        "total": len(results),
        "safe": len(safe),
        "risky": len(risky),
        "items": results,
    }
    report_path = Path(image_dir) / "_risk_report.json"
    with open(report_path, 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"风险评分完成: {summary['total']} 条, 安全 {summary['safe']}, 高风险 {summary['risky']}")
    print(f"详细报告: {report_path}")
    if risky:
        print("高风险样本:")
        for r in risky[:5]:
            print(f"  {r['image']}: {r['details']} (risk={r['risk']})")
    return summary

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", default="bracelet_frames")
    args = parser.parse_args()
    score_all_labels(args.image_dir)
