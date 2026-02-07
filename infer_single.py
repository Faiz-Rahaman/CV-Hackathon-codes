import argparse
import json
import os
from PIL import Image, ImageDraw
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


def load_model(checkpoint: str, device: torch.device):
    if checkpoint is None:
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
        model.to(device).eval()
        return model
    # try torchscript
    try:
        model = torch.jit.load(checkpoint, map_location=device)
        model.to(device).eval()
        return model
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


def draw_boxes(img: Image.Image, boxes, labels, scores, label_names=None):
    draw = ImageDraw.Draw(img)
    for (x1, y1, x2, y2), lab, sc in zip(boxes, labels, scores):
        draw.rectangle([x1, y1, x2, y2], outline=(255,0,0), width=2)
        ilab = int(lab)
        name = str(ilab)
        if label_names:
            idx = ilab - 1
            if 0 <= idx < len(label_names):
                name = f"{ilab}:{label_names[idx]}"
        draw.text((x1+3, y1+3), f"{name} {sc:.2f}", fill=(255,0,0))
    return img


def main():
    p = argparse.ArgumentParser(description='Single-image inference with COCO Faster R-CNN')
    p.add_argument('--image', '-i', required=False, default='VisDrone2019-DET-val/images/0000001_02999_d_0000005.jpg', help='Path to input image (default set in script)')
    p.add_argument('--checkpoint', '-c', default=None, help='Path to model checkpoint (TorchScript or state_dict). If omitted, uses COCO-pretrained Faster R-CNN')
    p.add_argument('--device', '-d', default='cpu', help='cpu or cuda')
    p.add_argument('--score', '-s', type=float, default=0.3, help='Confidence threshold')
    p.add_argument('--out', '-o', default='out.jpg', help='Path to save visualization (defaults to out.jpg)')
    p.add_argument('--label_map', default=None, help='Optional JSON mapping file to remap class ids')
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() and 'cuda' in args.device else 'cpu')
    model = load_model(args.checkpoint, device)

    label_map = None
    if args.label_map:
        try:
            with open(args.label_map, 'r') as f:
                label_map = json.load(f)
        except Exception as e:
            print('Failed to load label_map:', e)
            label_map = None

    img = Image.open(args.image).convert('RGB')
    tensor = F.to_tensor(img).to(device)
    with torch.no_grad():
        outputs = model([tensor])
    out = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
    boxes = out.get('boxes').cpu().numpy()
    scores = out.get('scores').cpu().numpy()
    labels = out.get('labels').cpu().numpy() if out.get('labels') is not None else [0]*len(scores)

    keep = scores >= args.score
    boxes = boxes[keep]
    scores = scores[keep]
    labels = labels[keep]

    # apply label_map if provided
    if label_map:
        mapped = []
        for lab in labels:
            labm = label_map.get(str(int(lab)), label_map.get(int(lab), None))
            mapped.append(int(labm) if labm is not None else int(lab))
        labels = mapped

    # print detections: x y w h score class_id class_name
    for (x1, y1, x2, y2), sc, lab in zip(boxes, scores, labels):
        x = float(x1); y = float(y1); w = float(x2 - x1); h = float(y2 - y1)
        name = COCO_CLASSES[int(lab)-1] if 0 < int(lab) <= len(COCO_CLASSES) else str(int(lab))
        print(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f} {sc:.4f} {int(lab)} {name}")

    if args.out:
        vis = img.copy()
        draw_boxes(vis, boxes, labels, scores, label_names=COCO_CLASSES)
        vis.save(args.out)

if __name__ == '__main__':
    main()
