import json, cv2, shutil, yaml, sys
from pathlib import Path

def prepare_dataset(image_dir="bracelet_frames", class_name="bracelet"):
    frame_dir = Path(image_dir)
    labels_dir = frame_dir / "labels"
    train_dir = Path("bracelet_data") / "train"
    labels_out = train_dir / "labels"
    imgs_out = train_dir / "images"
    labels_dir.mkdir(exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)
    imgs_out.mkdir(parents=True, exist_ok=True)

    count = 0
    for jpath in sorted(frame_dir.glob('*.json')):
        with open(jpath) as f:
            data = json.load(f)
        img = cv2.imread(str(frame_dir / data['imagePath']))
        if img is None: continue
        h, w = img.shape[:2]
        with open(labels_dir / f'{jpath.stem}.txt', 'w') as f:
            for s in data.get('shapes', []):
                xs = [p[0] for p in s['points']]
                ys = [p[1] for p in s['points']]
                cx = (min(xs)+max(xs))/2/w
                cy = (min(ys)+max(ys))/2/h
                bw = (max(xs)-min(xs))/w
                bh = (max(ys)-min(ys))/h
                f.write(f'0 {cx} {cy} {bw} {bh}\n')
        shutil.copy2(frame_dir / f'{jpath.stem}.jpg', imgs_out / f'{jpath.stem}.jpg')
        shutil.copy2(labels_dir / f'{jpath.stem}.txt', labels_out / f'{jpath.stem}.txt')
        count += 1

    with open(Path("bracelet_data") / "dataset.yaml", 'w') as f:
        yaml.dump({'path': Path("bracelet_data").absolute(),
                   'train': 'train/images', 'val': 'train/images',
                   'nc': 1, 'names': {0: class_name}}, f)

    print(f"已准备 {count} 张标注图片")
    return count

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", default="bracelet_frames")
    parser.add_argument("--class_name", default="bracelet")
    args = parser.parse_args()
    prepare_dataset(args.image_dir, args.class_name)
