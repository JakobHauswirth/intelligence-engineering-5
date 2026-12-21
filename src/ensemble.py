"""Bagging-Ensemble für Ultralytics-YOLO (Experiment D2).

- `bootstrap_sample(...)`: Stichprobe mit Zurücklegen aus der Trainingsliste
- `predict(...)`: Vorhersagen eines Modells für einen Split, gesammelt im Ultralytics-Validator (wie `model.val()`)
- `fuse(...)`: Vorhersagen mehrerer Modelle je Bild kombinieren – NMS (torchvision) oder WBF (ensemble-boxes)
- `evaluate(...)`: Precision, Recall, mAP50, mAP50-95 mit derselben Zuordnung und Mittelung wie Ultralytics
- `measure_latency(...)`: Zeit je Bild (Batch 1) für ein Modell oder ein Ensemble inkl. Kombination
- `log_evaluation_run(...)`: Ergebnis einer reinen Auswertung (z. B. Ensemble) als MLflow-Run

Kurzform:
    preds = [predict(w, data_yaml, "test", imgsz=320)[0] for w in weights]   # je Modell: {Bildpfad: Detections}
    ens = fuse(preds, method="nms", iou_thr=0.6)
    summary, per_class = evaluate(ens, load_ground_truth(test_images), names)
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .mlflow_tracking import label_file

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)     # wie Ultralytics/COCO: mAP50-95 = Mittel über 10 Schwellen


@dataclass
class Detections:
    boxes: np.ndarray       # (N, 4) xyxy in Pixeln
    scores: np.ndarray      # (N,)
    classes: np.ndarray     # (N,) int

    @staticmethod
    def empty() -> "Detections":
        return Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int))

    def __len__(self) -> int:
        return len(self.scores)


# ----------------------------------------------------------------------------------------------
# Bootstrap
# ----------------------------------------------------------------------------------------------
def bootstrap_sample(items: list, size: int | None = None, seed: int = 0) -> list:
    """`size` Ziehungen mit Zurücklegen (Standard: so viele wie `items`)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(items), size or len(items))
    return [items[i] for i in idx]


def bootstrap_stats(sample: list, population: list) -> dict:
    counts = pd.Series([str(s) for s in sample]).value_counts()
    return {
        "Ziehungen": len(sample),
        "verschiedene Bilder": int(counts.size),
        "Anteil des Trainingssets": counts.size / len(set(map(str, population))),
        "nie gezogen (out-of-bag)": len(set(map(str, population))) - int(counts.size),
        "1× gezogen": int((counts == 1).sum()),
        "2× gezogen": int((counts == 2).sum()),
        "≥ 3× gezogen": int((counts >= 3).sum()),
        "max. Wiederholungen": int(counts.max()),
    }


# ----------------------------------------------------------------------------------------------
# Ground Truth und Vorhersagen
# ----------------------------------------------------------------------------------------------
def load_ground_truth(images: list[Path]) -> dict[str, tuple[np.ndarray, np.ndarray, tuple[int, int]]]:
    """{Bildpfad: (Klassen, Boxen xyxy in Pixeln, (Breite, Höhe))} aus den YOLO-Labeldateien."""
    from PIL import Image

    gt = {}
    for img in images:
        img = Path(img)
        with Image.open(img) as im:
            w, h = im.size
        lbl = label_file(img)
        rows = [line.split() for line in (lbl.read_text().splitlines() if lbl.exists() else []) if line.strip()]
        a = np.array(rows, dtype=float).reshape(-1, 5)
        xc, yc, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
        gt[str(img)] = (a[:, 0].astype(int), np.stack([xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], 1), (w, h))
    return gt


def _detections(result) -> Detections:
    b = result.boxes
    return Detections(b.xyxy.cpu().numpy().astype(np.float32), b.conf.cpu().numpy().astype(np.float32),
                      b.cls.cpu().numpy().astype(int))


def predict(weights: str | Path, data_yaml: str | Path, split: str, imgsz: int, device=None, batch: int = 32,
            conf: float = 0.001, iou: float = 0.7, max_det: int = 300,
            save_dir: Path | None = None) -> tuple[dict[str, Detections], dict]:
    """Vorhersagen eines Modells für einen Split – gesammelt während eines normalen `model.val()`.

    So sind Vorverarbeitung und NMS exakt die der Ultralytics-Auswertung (u. a. darf eine Box mehrere Klassen
    bekommen, `multi_label`); `model.predict()` weicht davon ab. Rückgabe: ({Bildpfad: Detections in
    Pixeln des Originalbilds}, Ultralytics-Metriken als Kontrollwert)."""
    import tempfile

    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionValidator

    collected: dict[str, Detections] = {}

    class Collector(DetectionValidator):
        def update_metrics(self, preds, batch_data):
            super().update_metrics(preds, batch_data)
            for si, pred in enumerate(preds):
                pbatch = self._prepare_batch(si, batch_data)
                scaled = self.scale_preds(pred, pbatch) if len(pred["cls"]) else pred
                collected[str(Path(pbatch["im_file"]).resolve())] = Detections(
                    scaled["bboxes"].cpu().numpy().astype(np.float32), scaled["conf"].cpu().numpy().astype(np.float32),
                    scaled["cls"].cpu().numpy().astype(int))

    out_dir = Path(save_dir or tempfile.mkdtemp(prefix="ensemble_val_"))
    m = YOLO(str(weights)).val(data=str(data_yaml), split=split, imgsz=imgsz, batch=batch, device=device, conf=conf,
                               iou=iou, max_det=max_det, plots=False, verbose=False, validator=Collector,
                               project=str(out_dir.parent), name=out_dir.name, exist_ok=True)
    reference = {"precision": float(m.box.mp), "recall": float(m.box.mr),
                 "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map)}
    return collected, reference


# ----------------------------------------------------------------------------------------------
# Kombination
# ----------------------------------------------------------------------------------------------
def fuse_nms(members: list[Detections], iou_thr: float, max_det: int = 300) -> Detections:
    """Alle Boxen der Modelle zusammenlegen, je Klasse die stärkste behalten, überlappende verwerfen."""
    import torch
    from torchvision.ops import batched_nms

    members = [m for m in members if len(m)]
    if not members:
        return Detections.empty()
    boxes = np.concatenate([m.boxes for m in members])
    scores = np.concatenate([m.scores for m in members])
    classes = np.concatenate([m.classes for m in members])
    keep = batched_nms(torch.from_numpy(boxes).float(), torch.from_numpy(scores).float(),
                       torch.from_numpy(classes).long(), iou_thr)[:max_det].numpy()
    return Detections(boxes[keep], scores[keep], classes[keep])


def fuse_wbf(members: list[Detections], size: tuple[int, int], iou_thr: float, skip_box_thr: float = 0.001,
             conf_type: str = "avg", max_det: int = 300) -> Detections:
    """Überlappende Boxen gleicher Klasse zu einer gewichteten Box verschmelzen. Mit conf_type="avg" bekommt
    eine Box, die nur ein Teil der Modelle gefunden hat, eine entsprechend niedrigere Konfidenz."""
    from ensemble_boxes import weighted_boxes_fusion

    if not any(len(m) for m in members):
        return Detections.empty()
    w, h = size
    scale = np.array([w, h, w, h], dtype=np.float32)
    norm, kept = [], []
    for m in members:
        b = np.clip(m.boxes / scale, 0, 1)
        ok = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])      # Boxen ohne Fläche (selten, sehr niedrige Konfidenz)
        norm.append(b[ok]), kept.append(ok)
    boxes, scores, labels = weighted_boxes_fusion(
        norm, [m.scores[ok] for m, ok in zip(members, kept)], [m.classes[ok] for m, ok in zip(members, kept)],
        iou_thr=iou_thr, skip_box_thr=skip_box_thr, conf_type=conf_type)
    if not len(scores):
        return Detections.empty()
    order = np.argsort(-scores, kind="stable")[:max_det]
    return Detections((boxes[order] * scale).astype(np.float32), scores[order].astype(np.float32),
                      labels[order].astype(int))


def fuse(per_model: list[dict[str, Detections]], method: str, iou_thr: float,
         sizes: dict[str, tuple[int, int]] | None = None, **kwargs) -> dict[str, Detections]:
    """Kombiniert die Vorhersagen mehrerer Modelle Bild für Bild. method: "nms" oder "wbf"."""
    keys = per_model[0].keys()
    if method == "nms":
        return {k: fuse_nms([p[k] for p in per_model], iou_thr, **kwargs) for k in keys}
    if method == "wbf":
        if sizes is None:
            raise ValueError("WBF braucht die Bildgrößen (sizes)")
        return {k: fuse_wbf([p[k] for p in per_model], sizes[k], iou_thr, **kwargs) for k in keys}
    raise ValueError(f"Unbekannte Methode '{method}' (erlaubt: nms, wbf)")


# ----------------------------------------------------------------------------------------------
# Auswertung (wie Ultralytics DetectionValidator)
# ----------------------------------------------------------------------------------------------
def _match(iou: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Greedy-Zuordnung wie Ultralytics: Vorhersagen (Spalten, nach Konfidenz sortiert) nacheinander dem
    besten noch freien Label (Zeilen) zuordnen – getrennt für jede IoU-Schwelle."""
    result = np.zeros((iou.shape[1], len(thresholds)), dtype=bool)
    matched = np.zeros((iou.shape[0], len(thresholds)), dtype=bool)
    cols = np.arange(len(thresholds))
    for j in np.flatnonzero((iou >= thresholds.min()).any(0)):
        available = np.where(matched, 0, iou[:, j, None])
        k = available.argmax(0)
        hits = available[k, cols] >= thresholds
        result[j] = hits
        matched[k, cols] |= hits
    return result


def evaluate(preds: dict[str, Detections], gt: dict, names: dict[int, str]) -> tuple[dict, pd.DataFrame]:
    """(Gesamtmetriken, Metriken je Klasse). Precision/Recall beim Konfidenzwert mit dem besten mittleren F1,
    mAP als Mittel über alle Klassen, die im Ground Truth vorkommen – wie `model.val()`."""
    import torch
    from ultralytics.utils.metrics import ap_per_class, box_iou

    tps, confs, pcls, tcls = [], [], [], []
    for key, (gcls, gboxes, _) in gt.items():
        d = preds.get(key, Detections.empty())
        order = np.argsort(-d.scores, kind="stable")
        boxes, scores, classes = d.boxes[order], d.scores[order], d.classes[order]
        tcls.append(gcls)
        if not len(scores):
            continue
        if len(gcls):
            iou = box_iou(torch.from_numpy(gboxes).float(), torch.from_numpy(boxes).float()).numpy()
            tp = _match(iou * (gcls[:, None] == classes[None, :]), IOU_THRESHOLDS)
        else:
            tp = np.zeros((len(scores), len(IOU_THRESHOLDS)), dtype=bool)
        tps.append(tp), confs.append(scores), pcls.append(classes)

    tcls = np.concatenate(tcls) if tcls else np.zeros(0, int)
    present = sorted(set(tcls.tolist()))
    if not tps:      # keine einzige Vorhersage
        per_class = pd.DataFrame([{"klasse": names[c], "labels": int((tcls == c).sum()), "precision": 0.0,
                                   "recall": 0.0, "mAP50": 0.0, "mAP50-95": 0.0} for c in present])
        return {"precision": 0.0, "recall": 0.0, "mAP50": 0.0, "mAP50-95": 0.0}, per_class

    _, _, p, r, _, ap, classes, *_ = ap_per_class(np.concatenate(tps), np.concatenate(confs),
                                                  np.concatenate(pcls), tcls, names=names)
    per_class = pd.DataFrame([{"klasse": names[int(c)], "labels": int((tcls == c).sum()), "precision": float(p[i]),
                               "recall": float(r[i]), "mAP50": float(ap[i, 0]), "mAP50-95": float(ap[i].mean())}
                              for i, c in enumerate(classes)])
    summary = {"precision": float(p.mean()), "recall": float(r.mean()),
               "mAP50": float(ap[:, 0].mean()), "mAP50-95": float(ap.mean())}
    return summary, per_class


# ----------------------------------------------------------------------------------------------
# Latenz
# ----------------------------------------------------------------------------------------------
def measure_latency(weights: list[str | Path], images: list[Path], imgsz: int, device=None,
                    method: str | None = None, iou_thr: float = 0.6, conf: float = 0.25,
                    warmup: int = 10) -> dict:
    """Zeit je Bild bei Batch 1 – so wie die Spiegelkamera Bild für Bild liefert.

    Gemessen wird von Bild (bereits im Speicher) bis zu den fertigen Boxen: Vorverarbeitung, Netz,
    NMS und – beim Ensemble – alle Modelle nacheinander plus die Kombination (`method`).
    `conf` ist die Schwelle für den Einsatz, nicht die 0.001 der mAP-Auswertung."""
    import cv2
    from ultralytics import YOLO

    models = [YOLO(str(w)) for w in weights]
    arrays = [cv2.imread(str(p)) for p in images]

    def once(img):
        members = [_detections(m.predict(img, imgsz=imgsz, conf=conf, device=device, verbose=False)[0])
                   for m in models]
        if len(members) > 1:
            h, w = img.shape[:2]
            fuse_nms(members, iou_thr) if method == "nms" else fuse_wbf(members, (w, h), iou_thr, skip_box_thr=conf)

    for img in (arrays * (warmup // max(len(arrays), 1) + 1))[:warmup]:
        once(img)
    times = []
    for img in arrays:
        t0 = time.perf_counter()
        once(img)
        times.append((time.perf_counter() - t0) * 1000)
    t = np.array(times)
    return {"latency_ms": float(np.median(t)), "latency_ms_mean": float(t.mean()),
            "latency_ms_p95": float(np.percentile(t, 95)), "fps": float(1000 / np.median(t)), "images": len(t)}


# ----------------------------------------------------------------------------------------------
# MLflow
# ----------------------------------------------------------------------------------------------
def log_evaluation_run(mlflow, experiment_id: str, run_name: str, key: str, params: dict, metrics: dict,
                       artifacts: list[Path] = (), tags: dict | None = None) -> str:
    """Reine Auswertung (ohne Training) als MLflow-Run. Gleiche Konfiguration → derselbe Run wird
    aktualisiert statt dupliziert. Gibt die Run-ID zurück."""
    eval_hash = hashlib.sha1(json.dumps({"key": key, **params}, sort_keys=True, default=str).encode()).hexdigest()[:12]
    runs = mlflow.search_runs(experiment_ids=[experiment_id], filter_string=f"tags.eval_hash = '{eval_hash}'",
                              order_by=["attributes.start_time DESC"], max_results=1)
    run_id = None if runs.empty else runs.iloc[0]["run_id"]
    with mlflow.start_run(experiment_id=experiment_id, run_id=run_id,
                          run_name=None if run_id else run_name) as run:
        if run_id is None:
            mlflow.set_tags({"experiment": key, "eval_hash": eval_hash, "run_type": "evaluation",
                             **{k: str(v) for k, v in (tags or {}).items()}})
            mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
        mlflow.log_metrics(metrics)
        for f in artifacts:
            mlflow.log_artifact(str(f), "evaluation")
        return run.info.run_id
