import cv2, json, base64, io, requests, re, yaml
from pathlib import Path
from PIL import Image

def load_config(config_path="configs.yaml"):
    cfg = yaml.safe_load(Path(config_path).read_text()) if Path(config_path).exists() else {}
    return cfg.get("label_policy", {})

def risk_score_label(bbox, img_h, img_w, policy):
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    area = bw * bh
    img_area = img_h * img_w
    ratio = area / img_area
    min_area = policy.get("min_box_area", 32) ** 2

    score = 1.0
    reasons = []
    if area < min_area:
        score *= 0.3; reasons.append("box太小")
    if ratio < 0.005:
        score *= 0.5; reasons.append("占比过小")
    if ratio > 0.8:
        score *= 0.4; reasons.append("占比过大")
    aspect = bw / bh if bw > bh else bh / bw
    if aspect > 5:
        score *= 0.6; reasons.append("长宽比异常")
    if x1 < 5 or y1 < 5 or x2 > img_w - 5 or y2 > img_h - 5:
        score *= 0.7; reasons.append("贴边")
    return round(score, 3), reasons

def label_images(image_dir, api_key, class_name="bracelet", config_path="configs.yaml"):
    policy = load_config(config_path)
    frame_dir = Path(image_dir)
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}

    results = {"ok": 0, "fail": 0, "risky": [], "labels": {}}
    for fpath in sorted(frame_dir.glob('*.jpg')):
        jpath = frame_dir / f'{fpath.stem}.json'
        if jpath.exists():
            results["ok"] += 1
            continue

        img = cv2.imread(str(fpath))
        if img is None: continue
        h, w = img.shape[:2]
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        buf = io.BytesIO()
        pil.save(buf, format='JPEG', quality=90)
        b64 = base64.b64encode(buf.getvalue()).decode()

        print(f'{fpath.name}: ', end='')
        payload = {
            "model": "qwen-vl-plus",
            "input": {"messages": [{"role": "user", "content": [
                {"text": f"图中有一串{class_name}（珠子手链）。输出四个整数: x1 y1 x2 y2，框要紧贴手串边缘。不要解释。"},
                {"image": f"data:image/jpeg;base64,{b64}"}
            ]}]},
            "parameters": {"max_tokens": 50, "temperature": 0.01}
        }
        bbox = None
        try:
            resp = requests.post(
                "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
                headers=headers, json=payload, timeout=30
            )
            if resp.status_code == 200:
                text = resp.json()["output"]["choices"][0]["message"]["content"]
                if isinstance(text, list): text = text[0]["text"]
                nums = list(map(int, re.findall(r'\d+', text)))
                if len(nums) >= 4:
                    x1, y1, x2, y2 = nums[:4]
                    if x1 < x2 and y1 < y2 and x2-x1 > 30 and y2-y1 > 30:
                        bbox = (x1, y1, x2, y2)
        except: pass

        if bbox:
            x1, y1, x2, y2 = bbox
            x1, x2 = max(0, x1), min(w, x2)
            y1, y2 = max(0, y1), min(h, y2)
            shapes = [{"label": class_name, "points": [[x1,y1],[x2,y1],[x2,y2],[x1,y2]],
                       "shape_type": "rectangle", "flags": {}}]
            with open(jpath, 'w') as f:
                json.dump({"version":"3.0.2","flags":{},"shapes":shapes,
                           "imagePath":fpath.name,"imageData":None,
                           "imageHeight":h,"imageWidth":w}, f, indent=2)
            score, reasons = risk_score_label((x1,y1,x2,y2), h, w, policy)
            results["labels"][fpath.name] = {"bbox": [x1,y1,x2,y2], "score": score, "reasons": reasons}
            if score < 0.7:
                results["risky"].append(fpath.name)
                print(f'  -> ({x1},{y1},{x2},{y2}) risk={score}')
            else:
                print(f'  -> ({x1},{y1},{x2},{y2})')
            results["ok"] += 1
        else:
            print(f'  -> FAIL')
            results["fail"] += 1

    print(f'\n标注完成: {results["ok"]} OK, {results["fail"]} FAIL, {len(results["risky"])} 高风险')
    return results

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", default="bracelet_frames")
    parser.add_argument("--class_name", default="bracelet")
    parser.add_argument("--api_key", default="sk-2c3b0ee1ee9d4615b95dd3169c4c861d")
    args = parser.parse_args()
    label_images(args.image_dir, args.api_key, args.class_name)
