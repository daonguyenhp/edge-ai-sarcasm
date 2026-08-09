import csv
import json
import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import torch


def ensure_dir(path):
	os.makedirs(path, exist_ok=True)


def _safe_div(numerator, denominator):
	return float(numerator) / float(denominator) if denominator else 0.0


def confusion_matrix_from_predictions(y_true, y_pred, num_classes):
	cm = np.zeros((num_classes, num_classes), dtype=np.int64)
	for t, p in zip(y_true, y_pred):
		cm[int(t), int(p)] += 1
	return cm


def classification_report_from_cm(cm, class_names):
	support = cm.sum(axis=1)
	pred_support = cm.sum(axis=0)
	tp = np.diag(cm)

	per_class = {}
	precisions = []
	recalls = []
	f1s = []

	for idx, name in enumerate(class_names):
		precision = _safe_div(tp[idx], pred_support[idx])
		recall = _safe_div(tp[idx], support[idx])
		f1 = _safe_div(2 * precision * recall, precision + recall)

		per_class[name] = {
			"precision": precision,
			"recall": recall,
			"f1": f1,
			"support": int(support[idx]),
		}
		precisions.append(precision)
		recalls.append(recall)
		f1s.append(f1)

	total = int(support.sum())
	accuracy = _safe_div(int(tp.sum()), total)

	macro_precision = float(np.mean(precisions)) if precisions else 0.0
	macro_recall = float(np.mean(recalls)) if recalls else 0.0
	macro_f1 = float(np.mean(f1s)) if f1s else 0.0

	if total > 0:
		weighted_precision = float(np.sum(np.array(precisions) * support) / total)
		weighted_recall = float(np.sum(np.array(recalls) * support) / total)
		weighted_f1 = float(np.sum(np.array(f1s) * support) / total)
	else:
		weighted_precision = 0.0
		weighted_recall = 0.0
		weighted_f1 = 0.0

	summary = {
		"accuracy": accuracy,
		"macro_precision": macro_precision,
		"macro_recall": macro_recall,
		"macro_f1": macro_f1,
		"weighted_precision": weighted_precision,
		"weighted_recall": weighted_recall,
		"weighted_f1": weighted_f1,
		"total_samples": total,
	}

	return per_class, summary


@torch.no_grad()
def collect_predictions(model, loader, device, criterion=None):
	model.eval()

	all_labels = []
	all_preds = []
	all_confidences = []
	total_loss = 0.0
	total_count = 0

	for text_custom, text_ft, images, labels in loader:
		text_custom = text_custom.to(device)
		text_ft = text_ft.to(device)
		images = images.to(device)
		labels = labels.to(device)

		logits = model(text_custom, text_ft, images)

		if criterion is not None:
			loss = criterion(logits, labels)
			total_loss += loss.item() * labels.size(0)

		probs = torch.softmax(logits, dim=1)
		conf, pred = torch.max(probs, dim=1)

		all_labels.extend(labels.detach().cpu().tolist())
		all_preds.extend(pred.detach().cpu().tolist())
		all_confidences.extend(conf.detach().cpu().tolist())
		total_count += labels.size(0)

	avg_loss = _safe_div(total_loss, total_count) if criterion is not None else None

	return {
		"labels": all_labels,
		"preds": all_preds,
		"confidences": all_confidences,
		"loss": avg_loss,
		"count": total_count,
	}


def evaluate_predictions(y_true, y_pred, class_names):
	num_classes = len(class_names)
	cm = confusion_matrix_from_predictions(y_true, y_pred, num_classes)
	per_class, summary = classification_report_from_cm(cm, class_names)
	return cm, per_class, summary


def save_json(data, out_path):
	ensure_dir(os.path.dirname(out_path))
	with open(out_path, "w", encoding="utf-8") as f:
		json.dump(data, f, ensure_ascii=False, indent=2)


def save_history_csv(history, out_path):
	ensure_dir(os.path.dirname(out_path))
	keys = list(history.keys())
	rows = max((len(v) for v in history.values()), default=0)

	with open(out_path, "w", newline="", encoding="utf-8") as f:
		writer = csv.writer(f)
		writer.writerow(["epoch"] + keys)
		for i in range(rows):
			row = [i + 1]
			for key in keys:
				values = history.get(key, [])
				row.append(values[i] if i < len(values) else "")
			writer.writerow(row)


def save_predictions_csv(y_true, y_pred, confidences, class_names, out_path):
	ensure_dir(os.path.dirname(out_path))
	with open(out_path, "w", newline="", encoding="utf-8") as f:
		writer = csv.writer(f)
		writer.writerow(["sample_idx", "true_idx", "pred_idx", "true_label", "pred_label", "confidence"])
		for idx, (t, p, c) in enumerate(zip(y_true, y_pred, confidences)):
			writer.writerow([idx, int(t), int(p), class_names[int(t)], class_names[int(p)], float(c)])


def save_confusion_matrix_csv(cm, class_names, out_path):
	ensure_dir(os.path.dirname(out_path))
	with open(out_path, "w", newline="", encoding="utf-8") as f:
		writer = csv.writer(f)
		writer.writerow(["true/pred"] + class_names)
		for i, row in enumerate(cm):
			writer.writerow([class_names[i]] + row.tolist())


def save_confusion_matrix_figure(cm, class_names, out_path):
	ensure_dir(os.path.dirname(out_path))
	fig, ax = plt.subplots(figsize=(7, 6))
	im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
	fig.colorbar(im, ax=ax)
	ax.set_title("Confusion Matrix")
	ax.set_xlabel("Predicted")
	ax.set_ylabel("True")
	ax.set_xticks(np.arange(len(class_names)))
	ax.set_yticks(np.arange(len(class_names)))
	ax.set_xticklabels(class_names, rotation=30, ha="right")
	ax.set_yticklabels(class_names)

	threshold = cm.max() / 2.0 if cm.size > 0 else 0.0
	for i in range(cm.shape[0]):
		for j in range(cm.shape[1]):
			value = int(cm[i, j])
			color = "white" if value > threshold else "black"
			ax.text(j, i, str(value), ha="center", va="center", color=color)

	fig.tight_layout()
	fig.savefig(out_path, dpi=180)
	plt.close(fig)


def make_run_dir(base_output_dir, run_name=None):
	run_name = run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
	run_dir = os.path.join(base_output_dir, run_name)
	ensure_dir(run_dir)
	return run_dir


def export_experiment_artifacts(
	run_dir,
	history,
	cm,
	class_names,
	per_class_report,
	summary_report,
	y_true,
	y_pred,
	confidences,
	config=None,
):
	ensure_dir(run_dir)

	save_history_csv(history, os.path.join(run_dir, "history.csv"))
	save_confusion_matrix_csv(cm, class_names, os.path.join(run_dir, "confusion_matrix.csv"))
	save_confusion_matrix_figure(cm, class_names, os.path.join(run_dir, "confusion_matrix.png"))
	save_predictions_csv(
		y_true,
		y_pred,
		confidences,
		class_names,
		os.path.join(run_dir, "predictions.csv"),
	)

	report_payload = {
		"summary": summary_report,
		"per_class": per_class_report,
	}
	save_json(report_payload, os.path.join(run_dir, "classification_report.json"))

	if config is not None:
		save_json(config, os.path.join(run_dir, "run_config.json"))
