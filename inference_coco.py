import argparse
import os
import glob
from PIL import Image, ImageDraw
import torch
import torchvision
from torchvision.transforms import functional as F
from typing import List, Dict, Tuple
import sys
from dataclasses import dataclass
import re
import json


@dataclass
class Config:
	images: str = ""
	checkpoint: str = None
	out: str = "outputs"
	device: str = "cpu"
	score: float = 0.3
	eval: bool = False
	pred_dir: str = None
	gt_dir: str = None
	iou: float = 0.3
	max_images: int = None
	label_map: str = None

# Edit these defaults directly in-code if you prefer not to use CLI
DEFAULT_CONFIG = Config(
	images="./VisDrone2019-DET-val/images",
	checkpoint=None,
	out="outputs",
	device="cpu",
	score=0.3,
	eval=True,
	pred_dir=None,
	gt_dir="./VisDrone2019-DET-val/annotations",
	iou=0.3,
	max_images=100,
	label_map=None,
)


def load_model(checkpoint_path: str, device: torch.device):
	"""Load a detection model. If checkpoint_path is None, load a COCO-pretrained Faster R-CNN.
	Supports TorchScript model files and state_dict checkpoints saved with torch.save().
	"""
	if checkpoint_path is None:
		model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
		return model.eval().to(device)

	# Try loading TorchScript first
	try:
		model = torch.jit.load(checkpoint_path, map_location=device)
		model.to(device)
		model.eval()
		return model
	except Exception:
		pass

	# Otherwise assume it's a state_dict
	# Build a Faster R-CNN backbone; user can change this code if their checkpoint uses a different architecture
	model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=False)
	sd = torch.load(checkpoint_path, map_location=device)
	# Extract nested keys if necessary
	if isinstance(sd, dict) and ("model" in sd or "state_dict" in sd):
		if "model" in sd:
			state = sd["model"]
		else:
			state = sd["state_dict"]
	else:
		state = sd

	# Strip 'module.' prefix if present
	new_state = {}
	for k, v in state.items():
		name = k.replace("module.", "")
		new_state[name] = v

	model.load_state_dict(new_state)
	model.to(device)
	model.eval()
	return model


def draw_boxes(image: Image.Image, boxes, labels, scores, label_names=None, color=(255, 0, 0)):
	draw = ImageDraw.Draw(image)
	for (x1, y1, x2, y2), lab, sc in zip(boxes, labels, scores):
		draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
		text = f"{lab}:{sc:.2f}" if label_names is None else f"{label_names.get(lab, lab)}:{sc:.2f}"
		text_pos = (x1 + 3, y1 + 3)
		draw.text(text_pos, text, fill=color)
	return image


def run_inference(images_dir: str, checkpoint: str, out_dir: str, device_str: str, score_thresh: float, max_images: int = None, label_map: Dict = None):
	device = torch.device(device_str if torch.cuda.is_available() and 'cuda' in device_str else 'cpu')
	model = load_model(checkpoint, device)

	os.makedirs(out_dir, exist_ok=True)

	# If the provided path is a VisDrone dataset root that contains an `images/` folder,
	# use that folder. Otherwise treat the path as an images folder.
	if os.path.isdir(os.path.join(images_dir, "images")):
		images_dir = os.path.join(images_dir, "images")

	# Find images recursively (jpg, jpeg, png)
	patterns = ["**/*.jpg", "**/*.jpeg", "**/*.png", "**/*.JPG", "**/*.PNG"]
	image_paths = []
	for p in patterns:
		image_paths.extend(glob.glob(os.path.join(images_dir, p), recursive=True))
	image_paths = sorted(set(image_paths))
	if len(image_paths) == 0:
		print("No images found in", images_dir)
		return

	processed_count = 0
	for img_path in image_paths:
		if max_images is not None and processed_count >= max_images:
			break
		img_name = os.path.splitext(os.path.basename(img_path))[0]
		img = Image.open(img_path).convert("RGB")
		img_tensor = F.to_tensor(img).to(device)

		with torch.no_grad():
			outputs = model([img_tensor])

		if isinstance(outputs, (list, tuple)):
			out = outputs[0]
		else:
			out = outputs

		boxes = out.get('boxes')
		scores = out.get('scores')
		labels = out.get('labels')

		if boxes is None or scores is None:
			print(f"No detections for {img_path}")
			continue

		boxes = boxes.cpu().numpy()
		scores = scores.cpu().numpy()
		labels = labels.cpu().numpy() if labels is not None else [0] * len(scores)

		keep = scores >= score_thresh
		boxes = boxes[keep]
		scores = scores[keep]
		labels = labels[keep]

		# Save detections to a text file in simple VisDrone-like format: x y w h score label
		out_txt = os.path.join(out_dir, img_name + ".txt")
		with open(out_txt, 'w') as f:
			for (x1, y1, x2, y2), sc, lab in zip(boxes, scores, labels):
				w = x2 - x1
				h = y2 - y1
				out_lab = int(lab)
				# apply label mapping if provided (mapping keys may be str or int)
				if label_map is not None:
					mapped = None
					if isinstance(label_map, dict):
						mapped = label_map.get(str(out_lab), label_map.get(out_lab, None))
					if mapped is not None:
						out_lab = int(mapped)
				f.write(f"{x1:.2f} {y1:.2f} {w:.2f} {h:.2f} {sc:.4f} {int(out_lab)}\n")

		# Save visualization
		vis = img.copy()
		vis = draw_boxes(vis, boxes, labels, scores)
		vis.save(os.path.join(out_dir, img_name + "_pred.jpg"))

		print(f"Processed {img_path} -> {out_txt} ({len(boxes)} detections)")
		processed_count += 1


def _read_visdrone_txt(txt_path: str) -> List[Dict]:
	"""Read VisDrone-like txt file with lines: x y w h [score] label
	Returns list of dicts: {"bbox": (x1,y1,x2,y2), "label": int, "score": float or None}
	"""
	res = []
	if not os.path.isfile(txt_path):
		return res
	with open(txt_path, 'r') as f:
		for line in f:
			line = line.strip()
			if not line:
				continue
			# support comma-separated VisDrone format and whitespace-separated
			parts = [p for p in re.split(r'[,\s]+', line) if p != '']
			# Prediction format (6 fields): x y w h score label
			if len(parts) == 6:
				x, y, w, h, sc, label = parts
				score = float(sc)
			# VisDrone GT format (8 fields): x,y,w,h,score,category,ignored,occluded
			elif len(parts) >= 7:
				x, y, w, h = parts[0:4]
				label = int(parts[5])
				score = None
			# Alternative simple format (5 fields)
			elif len(parts) == 5:
				x, y, w, h, label = parts
				score = None
			else:
				continue
			x, y, w, h = float(x), float(y), float(w), float(h)
			res.append({"bbox": (x, y, x + w, y + h), "label": int(label), "score": score})
	return res


def _iou(boxA: Tuple[float, float, float, float], boxB: Tuple[float, float, float, float]) -> float:
	# boxes: x1,y1,x2,y2
	xA = max(boxA[0], boxB[0])
	yA = max(boxA[1], boxB[1])
	xB = min(boxA[2], boxB[2])
	yB = min(boxA[3], boxB[3])
	interW = max(0.0, xB - xA)
	interH = max(0.0, yB - yA)
	interArea = interW * interH
	boxAArea = max(0.0, boxA[2] - boxA[0]) * max(0.0, boxA[3] - boxA[1])
	boxBArea = max(0.0, boxB[2] - boxB[0]) * max(0.0, boxB[3] - boxB[1])
	den = boxAArea + boxBArea - interArea
	if den <= 0:
		return 0.0
	return interArea / den


def evaluate(pred_dir: str, gt_dir: str, iou_thresh: float = 0.5, label_map: Dict = None, debug: bool = False, ignore_class: bool = False) -> None:
	"""Evaluate predictions in `pred_dir` against ground-truths in `gt_dir`.
	Both directories should contain matching txt files per image.
	Prints precision, recall, F1 per-class and mAP@IoU.
	If ignore_class=True, evaluates spatial accuracy only (ignores class labels).
	"""
	# collect all files present in either folder
	pred_files = {os.path.splitext(f)[0]: os.path.join(pred_dir, f) for f in os.listdir(pred_dir) if f.lower().endswith('.txt')}
	gt_files = {os.path.splitext(f)[0]: os.path.join(gt_dir, f) for f in os.listdir(gt_dir) if f.lower().endswith('.txt')}
	all_keys = sorted(set(list(pred_files.keys()) + list(gt_files.keys())))

	# gather per-class GT counts and predictions
	gt_by_image = {}
	preds_all = []  # list of (image_id, score, bbox, label)
	gt_count_per_class = {}

	for key in all_keys:
		gts = _read_visdrone_txt(gt_files.get(key, ''))
		preds = _read_visdrone_txt(pred_files.get(key, ''))
		# remap predicted labels to GT label space if mapping provided
		if label_map is not None and isinstance(label_map, dict):
			for p in preds:
				orig = int(p['label'])
				mapped = label_map.get(str(orig), label_map.get(orig, None))
				if mapped is not None:
					p['label'] = int(mapped)
		gt_by_image[key] = gts
		for g in gts:
			lab = int(g['label'])
			gt_count_per_class[lab] = gt_count_per_class.get(lab, 0) + 1
		for p in preds:
			score = p['score'] if p['score'] is not None else 0.0
			preds_all.append((key, float(score), tuple(p['bbox']), int(p['label'])))

	if len(preds_all) == 0 and sum(gt_count_per_class.values()) == 0:
		print('No predictions or ground-truths found for evaluation.')
		return

	# get list of classes to evaluate (those present in GT)
	classes = sorted(gt_count_per_class.keys())

	# If ignore_class, treat everything as class 0 for spatial-only evaluation
	if ignore_class:
		print('(Evaluating spatial accuracy only, ignoring class labels)')
		# Remap all predictions and GT to class 0
		preds_all = [(img, score, bbox, 0) for img, score, bbox, _ in preds_all]
		gt_by_image = {k: [{"bbox": g["bbox"], "label": 0, "score": g["score"]} for g in gts] for k, gts in gt_by_image.items()}
		gt_count_per_class = {0: sum(gt_count_per_class.values())}
		classes = [0]

	if debug:
		print('\n=== DEBUG INFO ===')
		print(f'Total predictions: {len(preds_all)}')
		print(f'Total GT boxes: {sum(gt_count_per_class.values())}')
		print(f'Predictions per class:')
		pred_by_cls = {}
		for _, _, _, cls in preds_all:
			pred_by_cls[cls] = pred_by_cls.get(cls, 0) + 1
		for cls in classes:
			print(f'  Class {cls}: {pred_by_cls.get(cls, 0):4d} preds, {gt_count_per_class[cls]:4d} GT')
		print(f'\nSample predictions (first 5):')
		for i, (img_id, score, bbox, cls) in enumerate(preds_all[:5]):
			print(f'  Image={img_id}, Class={cls}, Score={score:.3f}, Box={[f"{v:.1f}" for v in bbox]}')
		print(f'\nSample GT (first image):')
		for key in list(all_keys)[:1]:
			for j, g in enumerate(gt_by_image.get(key, [])[:3]):
				print(f'  Image={key}, GT#{j}: Class={g["label"]}, Box={[f"{v:.1f}" for v in g["bbox"]]}')

	aps = {}
	precisions = {}
	recalls = {}
	f1s = {}

	for cls in classes:
		# filter preds for this class and sort by score desc
		cls_preds = [p for p in preds_all if p[3] == cls]
		cls_preds.sort(key=lambda x: x[1], reverse=True)
		# bookkeeping for matched gts per image
		matched_gts = {k: [False] * len(gt_by_image.get(k, [])) for k in gt_by_image}
		# for each prediction, determine TP/FP
		tp = []
		fp = []
		for img_id, score, bbox, _ in cls_preds:
			gts = gt_by_image.get(img_id, [])
			best_iou = 0.0
			best_idx = -1
			for idx, g in enumerate(gts):
				if int(g['label']) != cls:
					continue
				i = _iou(bbox, tuple(g['bbox']))
				if i > best_iou:
					best_iou = i
					best_idx = idx
			if best_iou >= iou_thresh and best_idx >= 0 and not matched_gts[img_id][best_idx]:
				tp.append(1)
				fp.append(0)
				matched_gts[img_id][best_idx] = True
			else:
				tp.append(0)
				fp.append(1)
		# accumulate
		cum_tp = 0
		cum_fp = 0
		prec = []
		rec = []
		for t, f in zip(tp, fp):
			cum_tp += t
			cum_fp += f
			if cum_tp + cum_fp > 0:
				prec.append(cum_tp / (cum_tp + cum_fp))
			else:
				prec.append(0.0)
			if gt_count_per_class.get(cls, 0) > 0:
				rec.append(cum_tp / gt_count_per_class[cls])
			else:
				rec.append(0.0)
		# compute AP: precision envelope and integration over recall
		if len(rec) == 0:
			ap = 0.0
			p_last = 0.0
			r_last = 0.0
		else:
			# make precision envelope
			m_prec = prec[:]
			for i in range(len(m_prec) - 2, -1, -1):
				m_prec[i] = max(m_prec[i], m_prec[i + 1])
			# integrate AP as sum (R_n - R_{n-1}) * P_n
			ap = 0.0
			prev_r = 0.0
			for p_i, r_i in zip(m_prec, rec):
				delta_r = r_i - prev_r
				if delta_r > 0:
					ap += p_i * delta_r
				prev_r = r_i
		# final precision/recall/f1
		final_prec = prec[-1] if len(prec) > 0 else 0.0
		final_rec = rec[-1] if len(rec) > 0 else 0.0
		final_f1 = (2 * final_prec * final_rec / (final_prec + final_rec)) if (final_prec + final_rec) > 0 else 0.0
		aps[cls] = ap
		precisions[cls] = final_prec
		recalls[cls] = final_rec
		f1s[cls] = final_f1

	# mean AP over classes that have GT
	map_val = 0.0
	if len(aps) > 0:
		map_val = sum(aps.values()) / len(aps)

	# print results
	print('Evaluation results:')
	print(f'mAP@{iou_thresh:.2f}: {map_val:.4f}')
	print('Per-class:')
	for cls in classes:
		print(f' Class {cls}: AP={aps.get(cls,0):.4f}, P={precisions.get(cls,0):.4f}, R={recalls.get(cls,0):.4f}, F1={f1s.get(cls,0):.4f}')



def parse_args():
	parser = argparse.ArgumentParser(description="Run inference on VisDrone images with a detection model")
	parser.add_argument('--images', '-i', required=False, help='Directory with input images (jpg/png). Not required for evaluation-only runs')
	parser.add_argument('--checkpoint', '-c', default=None, help='Path to model checkpoint (TorchScript or state_dict). If omitted, uses COCO-pretrained Faster R-CNN')
	parser.add_argument('--out', '-o', default='outputs', help='Output directory for predictions and visualizations')
	parser.add_argument('--device', '-d', default='cpu', help='Device string: "cpu" or "cuda"')
	parser.add_argument('--score', '-s', type=float, default=0.3, help='Score threshold for detections')
	# Evaluation options
	parser.add_argument('--eval', action='store_true', help='Run evaluation of predictions against ground-truths instead of running inference')
	parser.add_argument('--pred_dir', default=None, help='Directory with prediction txt files (if omitted, uses --out)')
	parser.add_argument('--gt_dir', default=None, help='Directory with ground-truth txt files for evaluation')
	parser.add_argument('--iou', type=float, default=0.5, help='IoU threshold for considering a detection as true positive')
	parser.add_argument('--max_images', type=int, default=None, help='Maximum number of images to process (inference)')
	parser.add_argument('--label_map', default=None, help='Path to JSON file mapping model class ids to GT class ids, e.g. {"3":1, "28":2}')
	parser.add_argument('--debug', action='store_true', help='Print detailed debug info during evaluation')
	parser.add_argument('--ignore_class', action='store_true', help='Ignore class labels and evaluate spatial accuracy only (match any pred to any GT by IoU)')
	return parser.parse_args()


if __name__ == '__main__':
	args = parse_args()
	# If the script is run with no CLI args, use DEFAULT_CONFIG values from the file.
	use_config = len(sys.argv) == 1
	if use_config:
		cfg = DEFAULT_CONFIG
	else:
		cfg = Config(
			images=args.images or DEFAULT_CONFIG.images,
			checkpoint=args.checkpoint if args.checkpoint is not None else DEFAULT_CONFIG.checkpoint,
			out=args.out or DEFAULT_CONFIG.out,
			device=args.device or DEFAULT_CONFIG.device,
			score=args.score,
			eval=args.eval,
			pred_dir=args.pred_dir or DEFAULT_CONFIG.pred_dir,
			gt_dir=args.gt_dir or DEFAULT_CONFIG.gt_dir,
			iou=args.iou,
			max_images=args.max_images if args.max_images is not None else DEFAULT_CONFIG.max_images,
			label_map=args.label_map if args.label_map is not None else DEFAULT_CONFIG.label_map,
		)

	if cfg.eval:
		pred_dir = cfg.pred_dir or cfg.out
		if cfg.gt_dir is None:
			print('Error: gt_dir must be set for evaluation (either in-code DEFAULT_CONFIG.gt_dir or via --gt_dir)')
			sys.exit(1)
		# load label map if provided
		label_map_obj = None
		if cfg.label_map:
			try:
				with open(cfg.label_map, 'r') as mf:
					label_map_obj = json.load(mf)
			except Exception as e:
				print('Failed to load label_map:', e)
				label_map_obj = None
		evaluate(pred_dir, cfg.gt_dir, cfg.iou, label_map=label_map_obj, debug=args.debug, ignore_class=args.ignore_class)
	else:
		if not cfg.images:
			print('Error: images directory must be set (either in-code DEFAULT_CONFIG.images or via --images)')
			sys.exit(1)
		# load label map if provided
		label_map_obj = None
		if cfg.label_map:
			try:
				with open(cfg.label_map, 'r') as mf:
					label_map_obj = json.load(mf)
			except Exception as e:
				print('Failed to load label_map:', e)
				label_map_obj = None
		run_inference(cfg.images, cfg.checkpoint, cfg.out, cfg.device, cfg.score, cfg.max_images, label_map=label_map_obj)