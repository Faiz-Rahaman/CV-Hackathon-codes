import os
import argparse
from huggingface_hub import hf_hub_download
from ultralytics import YOLO
from PIL import Image
import glob


def run(model_path, images_dir, out_dir, score, max_images=None):
    os.makedirs(out_dir, exist_ok=True)
    # load model from local weight file
    model = YOLO(model_path)
    # apply global overrides similar to the user's example
    model.overrides['conf'] = float(score)
    model.overrides['iou'] = 0.45
    model.overrides['agnostic_nms'] = False
    model.overrides['max_det'] = 1000
    # handle VisDrone dataset structure
    if os.path.isdir(os.path.join(images_dir, 'images')):
        images_dir = os.path.join(images_dir, 'images')
    patterns = ['**/*.jpg','**/*.jpeg','**/*.png']
    image_paths = []
    for p in patterns:
        image_paths.extend(glob.glob(os.path.join(images_dir, p), recursive=True))
    image_paths = sorted(set(image_paths))
    if len(image_paths) == 0:
        print('No images found')
        return
    count = 0
    for img_path in image_paths:
        if max_images and count >= max_images:
            break
        img_name = os.path.splitext(os.path.basename(img_path))[0]
        results = model.predict(img_path, device='cpu', verbose=False)
        r = results[0]
        boxes = r.boxes.xyxy.cpu().numpy() if hasattr(r.boxes, 'xyxy') else []
        scores = r.boxes.conf.cpu().numpy() if hasattr(r.boxes, 'conf') else []
        labels = r.boxes.cls.cpu().numpy().astype(int) if hasattr(r.boxes, 'cls') else []
        out_txt = os.path.join(out_dir, img_name + '.txt')
        with open(out_txt, 'w') as f:
            for (x1, y1, x2, y2), sc, lab in zip(boxes, scores, labels):
                w = float(x2) - float(x1)
                h = float(y2) - float(y1)
                f.write(f"{float(x1):.2f} {float(y1):.2f} {w:.2f} {h:.2f} {float(sc):.4f} {int(lab)}\n")
        # save visualization
        img = Image.open(img_path).convert('RGB')
        from PIL import ImageDraw
        draw = ImageDraw.Draw(img)
        for (x1, y1, x2, y2), sc, lab in zip(boxes, scores, labels):
            draw.rectangle([x1, y1, x2, y2], outline=(255,0,0), width=2)
            draw.text((x1+3, y1+3), f"{lab}:{sc:.2f}", fill=(255,0,0))
        img.save(os.path.join(out_dir, img_name + '_pred.jpg'))
        count += 1
        if count % 10 == 0:
            print(f'Processed {count} images')
    print(f'Done. Wrote predictions to {out_dir}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_repo', default='mshamrai/yolov8n-visdrone')
    parser.add_argument('--model_file', default='yolov8n-visdrone.pt')
    parser.add_argument('--images', default='./VisDrone2019-DET-val')
    parser.add_argument('--out', default='outputs_hf')
    parser.add_argument('--score', type=float, default=0.3)
    parser.add_argument('--max_images', type=int, default=None)
    args = parser.parse_args()

    model_repo = args.model_repo
    model_file = args.model_file
    print('Downloading model file from Hugging Face repo:', model_repo)
    try:
        model_path = hf_hub_download(repo_id=model_repo, filename=model_file)
    except Exception as e:
        print('Failed to download model file:', e)
        raise
    print('Downloaded model to', model_path)
    run(model_path, args.images, args.out, args.score, args.max_images)
