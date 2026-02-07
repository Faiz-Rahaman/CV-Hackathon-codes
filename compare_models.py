import argparse
import json
import os
from typing import List, Tuple
from PIL import Image, ImageDraw, ImageFont
import torch
import torchvision
from torchvision.transforms import functional as F

COCO_CLASSES = [
    'person','bicycle','car','motorcycle','airplane','bus','train','truck','boat','traffic light',
    'fire hydrant','stop sign','parking meter','bench','bird','cat','dog','horse','sheep','cow',
    'elephant','bear','zebra','giraffe','backpack','umbrella','handbag','tie','suitcase','frisbee',
    'skis','snowboard','sports ball','kite','baseball bat','baseball glove','skateboard','surfboard','tennis racket','bottle',
    'wine glass','cup','fork','knife','spoon','bowl','banana','apple','sandwich','orange',
    'broccoli','carrot','hot dog','pizza','donut','cake','chair','couch','potted plant','bed',
    'dining table','toilet','tv','laptop','mouse','remote','keyboard','cell phone','microwave','oven',
    'toaster','sink','refrigerator','book','clock','vase','scissors','teddy bear','hair drier','toothbrush'
]


def load_coco_model(checkpoint: str, device: torch.device):
    if checkpoint is None:
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
        return model.to(device).eval()
    # try torchscript
    try:
        model = torch.jit.load(checkpoint, map_location=device)
        return model.to(device).eval()
    except Exception:
        pass
    # assume state_dict
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=False)
    sd = torch.load(checkpoint, map_location=device)
    if isinstance(sd, dict) and ('model' in sd or 'state_dict' in sd):
        state = sd.get('model', sd.get('state_dict'))
    else:
        state = sd
    new_state = {k.replace('module.', ''): v for k, v in state.items()}
    model.load_state_dict(new_state)
    model.to(device).eval()
    return model


def load_yolo_model(yolo_weight: str):
    try:
        from ultralytics import YOLO
    except Exception as e:
        raise RuntimeError('ultralytics not installed. Install with `pip install ultralytics`') from e
    # ultralytics accepts local path or HF repo id in many setups; prefer local weight path
    return YOLO(yolo_weight)


def draw_boxes(img: Image.Image, boxes: List[Tuple[float, float, float, float]], labels: List[str], scores: List[float], color=(255,0,0)):
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    for (x1, y1, x2, y2), lab, sc in zip(boxes, labels, scores):
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        text = f"{lab} {sc:.2f}"
        draw.text((x1+3, y1+3), text, fill=color, font=font)
    return img


def box_xyxy_from_tensor(t):
    a = t.cpu().numpy()
    return [(float(x1), float(y1), float(x2), float(y2)) for x1, y1, x2, y2 in a]


def run_compare(image_path: str, yolo_weight: str, coco_checkpoint: str, out_path: str, score: float, device_str: str, label_map_path: str = None):
    device = torch.device(device_str if torch.cuda.is_available() and 'cuda' in device_str else 'cpu')
    # load models
    coco = load_coco_model(coco_checkpoint, device)
    yolo = None
    try:
        yolo = load_yolo_model(yolo_weight)
    except Exception as e:
        print('YOLO load warning:', e)

    # optional label map (map model ids -> readable names or target ids)
    label_map = None
    if label_map_path:
        try:
            with open(label_map_path, 'r') as f:
                label_map = json.load(f)
        except Exception as e:
            print('Failed to load label_map:', e)
            label_map = None

    img = Image.open(image_path).convert('RGB')
    img_tensor = F.to_tensor(img).to(device)

    # COCO inference
    coco_boxes, coco_scores, coco_labels = [], [], []
    with torch.no_grad():
        outputs = coco([img_tensor])
    out = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
    if out.get('boxes') is not None:
        coco_boxes = box_xyxy_from_tensor(out['boxes'])
        coco_scores = out['scores'].cpu().numpy().tolist()
        coco_labels = out['labels'].cpu().numpy().tolist()

    # YOLO inference (if available)
    yolo_boxes, yolo_scores, yolo_labels = [], [], []
    if yolo is not None:
        # ultralytics can accept image path
        preds = yolo.predict(source=image_path, conf=score, verbose=False)
        # preds is a list of Results; use first
        if len(preds) > 0:
            r = preds[0]
            # boxes in xyxy
            if hasattr(r, 'boxes') and r.boxes is not None:
                for b in r.boxes:
                    # b.xyxy, b.conf, b.cls
                    xy = b.xyxy.cpu().numpy().tolist()
                    if len(xy) > 0:
                        x1, y1, x2, y2 = xy[0]
                        yolo_boxes.append((float(x1), float(y1), float(x2), float(y2)))
                        yolo_scores.append(float(b.conf))
                        yolo_labels.append(int(b.cls))

    # Filter by score threshold
    coco_filtered = [(b, s, l) for b, s, l in zip(coco_boxes, coco_scores, coco_labels) if s >= score]
    yolo_filtered = [(b, s, l) for b, s, l in zip(yolo_boxes, yolo_scores, yolo_labels) if s >= score]

    # Prepare readable labels
    coco_label_names = [COCO_CLASSES[l - 1] if 0 < l <= len(COCO_CLASSES) else str(l) for _, _, l in coco_filtered]
    yolo_label_names = [str(l) for _, _, l in yolo_filtered]
    if label_map is not None:
        # map numeric ids to names if mapping provided
        mapped = []
        for _, _, l in coco_filtered:
            name = label_map.get(str(l), label_map.get(l, None))
            mapped.append(str(name) if name is not None else (COCO_CLASSES[l - 1] if 0 < l <= len(COCO_CLASSES) else str(l)))
        coco_label_names = mapped

    # Draw overlays on copies
    base = img.copy()
    base = draw_boxes(base, [b for b,_,_ in coco_filtered], [f"COCO:{n}" for n in coco_label_names], [s for _,s,_ in coco_filtered], color=(255,0,0))
    base = draw_boxes(base, [b for b,_,_ in yolo_filtered], [f"YOLO:{n}" for n in yolo_label_names], [s for _,s,_ in yolo_filtered], color=(0,0,255))

    # add simple legend
    draw = ImageDraw.Draw(base)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    draw.rectangle([5,5,210,55], fill=(255,255,255,200))
    draw.text((10,8), 'Red: COCO Faster R-CNN', fill=(255,0,0), font=font)
    draw.text((10,28), 'Blue: YOLO', fill=(0,0,255), font=font)

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    base.save(out_path)
    print(f"Saved comparison visualization to {out_path}")
    # print summary
    print(f"COCO detections: {len(coco_filtered)} (threshold {score})")
    print(f"YOLO detections: {len(yolo_filtered)} (threshold {score})")


def parse_args():
    p = argparse.ArgumentParser(description='Compare YOLO weight vs COCO on single image')
    p.add_argument('--image', '-i', default='VisDrone2019-DET-val/images/0000001_02999_d_0000005.jpg', help='Input image path')
    p.add_argument('--yolo', default='best.pt', help='Path to YOLO weight (ultralytics)')
    p.add_argument('--coco', default=None, help='Path to COCO checkpoint (TorchScript or state_dict). If omitted uses pretrained COCO model')
    p.add_argument('--out', '-o', default='compare_out.jpg', help='Output visualization path')
    p.add_argument('--score', '-s', type=float, default=0.3, help='Confidence threshold')
    p.add_argument('--device', '-d', default='cpu', help='Device string (cpu or cuda)')
    p.add_argument('--label_map', default=None, help='Optional JSON file mapping model ids to names')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    run_compare(args.image, args.yolo, args.coco, args.out, args.score, args.device, label_map_path=args.label_map)
