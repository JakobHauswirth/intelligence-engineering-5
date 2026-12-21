"""Experiment Tracking mit MLflow für Ultralytics-Trainings (YOLO, RT-DETR).

Funktioniert mit jedem Datensatz, den Ultralytics über eine Datensatz-YAML lesen kann
(Ordner wie bei KITTI oder Bildlisten wie bei Daimler), und mit beliebig vielen Experimenten.

Kurzform:
    from src.mlflow_tracking import Experiment, Tracker

    tracker = Tracker(PROJECT_ROOT, mlflow_experiment="kitti-model-comparison")
    experiments = [
        Experiment(key="v8n", name="YOLOv8n", data=DATA_YAML, weights="yolov8n.pt", dvc_files=[KITTI_DVC]),
        Experiment(key="v8l", name="YOLOv8l", data=DATA_YAML, weights="yolov8l.pt", dvc_files=[KITTI_DVC]),
    ]
    plan = tracker.plan(experiments, train_args=TRAIN_ARGS, seeds=[42])
    tracker.run(plan)
    tracker.compare(plan, baseline="v8n")

Pro Run werden protokolliert:
- Parameter: Modell, Hyperparameter, Bilder/Boxen je Split und Klasse, Datensatzversion (DVC-Hash)
- Metriken: Verlauf je Epoche (live während des Trainings), finale Precision/Recall/mAP50/mAP50-95
  auf best.pt, mAP50 je Klasse, Trainingszeit, trainierte Epochen
- Artefakte: Trainingsdiagramme, Confusion Matrix, results.csv, args.yaml, best.pt, Datensatz-YAML
- Tags: Experiment, Git-Commit, Konfigurations-Fingerabdruck

Ein fertiger Run mit identischer Konfiguration wird übersprungen; ein abgebrochener Run wird
mit Ultralytics `resume=True` im selben MLflow-Run fortgesetzt.

Mit `Experiment(..., train=False)` wird ein Modell nur ausgewertet (z. B. das vortrainierte Modell
ohne Fine-Tuning als Referenz); `class_names` benennt dabei Modellklassen für den Vergleich um.

Außerdem:
- `Tracker.promote(...)` registriert das beste Modell in der MLflow-Modellverwaltung (Alias "production")
- `Tracker.best_weights(...)` liefert best.pt eines fertigen Runs (lokal oder aus MLflow), `Tracker.run_id(...)` dessen Run-ID
- `near_duplicates(...)` sucht fast identische Bilder zwischen Training und Validierung (Data Leakage)
- `time_neighbors(...)` findet zeitlich benachbarte Video-Standbilder über Zeitstempel im Dateinamen
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
# Augmentation-Einstellungen von Ultralytics, die für jeden Trainings-Run als aug_* protokolliert werden
AUG_KEYS = ("hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective", "flipud",
            "fliplr", "bgr", "mosaic", "mixup", "cutmix", "copy_paste", "close_mosaic")   # nur Detektion
# Argumente, die das Ergebnis nicht (inhaltlich) verändern bzw. vom Rechner abhängen
_HASH_IGNORED_ARGS = {"device", "workers", "batch", "plots", "verbose", "exist_ok", "project", "name"}


# ----------------------------------------------------------------------------------------------
# Experimente
# ----------------------------------------------------------------------------------------------
@dataclass
class Experiment:
    """Ein Experiment = ein Trainingssetup, das mit anderen verglichen werden soll."""

    key: str                                    # Kurzname, z. B. "A" oder "v8n" (Spalte im Vergleich)
    name: str                                   # lesbarer Name, Präfix des MLflow-Runs
    data: Path                                  # Ultralytics-Datensatz-YAML
    description: str = ""
    weights: str = "yolov8n.pt"                 # Startgewichte (Name oder Pfad)
    model_type: str = "yolo"                    # "yolo" oder "rtdetr"
    dvc_files: list[Path] = field(default_factory=list)   # .dvc-Dateien der verwendeten Daten
    train_args: dict = field(default_factory=dict)        # Abweichungen von den gemeinsamen TRAIN_ARGS
    params: dict = field(default_factory=dict)            # zusätzliche Parameter fürs Logging
    tags: dict = field(default_factory=dict)
    artifacts: list[Path] = field(default_factory=list)   # zusätzliche Dateien, z. B. eine Aufteilung
    train: bool = True                          # False: nur auswerten (kein Training, kein Seed)
    class_names: dict = field(default_factory=dict)       # Modellklasse -> Name im Vergleich (nur Auswertung)


@dataclass
class PlannedRun:
    experiment: Experiment
    seed: int
    run_name: str
    config_hash: str
    train_args: dict
    data_version: str
    data_md5: str
    stats: dict


# ----------------------------------------------------------------------------------------------
# Datensatz-Statistik (liest dieselben Dateien wie Ultralytics)
# ----------------------------------------------------------------------------------------------
def _names(cfg: dict) -> dict[int, str]:
    names = cfg["names"]
    return {int(k): v for k, v in names.items()} if isinstance(names, dict) else dict(enumerate(names))


def list_images(yaml_path: Path, split: str) -> list[Path]:
    """Bilder eines Splits wie Ultralytics auflösen: Ordner, Listen-Datei oder Liste davon."""
    yaml_path = Path(yaml_path)
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    base = Path(cfg.get("path") or yaml_path.parent)
    if not base.is_absolute():
        base = (yaml_path.parent / base).resolve()
    entries = cfg[split] if isinstance(cfg[split], list) else [cfg[split]]
    images: list[Path] = []
    for entry in entries:
        entry = Path(entry) if Path(entry).is_absolute() else base / entry
        if entry.is_dir():
            images += sorted(p for p in entry.rglob("*") if p.suffix.lower() in IMG_SUFFIXES)
        elif entry.is_file() and entry.suffix.lower() == ".txt":
            for line in entry.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    images.append(entry.parent / line[2:] if line.startswith("./") else Path(line))
        elif entry.suffix.lower() in IMG_SUFFIXES:
            images.append(entry)
        else:
            raise FileNotFoundError(f"{split}-Eintrag in {yaml_path.name} nicht gefunden: {entry}")
    return images


def label_file(img: Path) -> Path:
    """Ultralytics-Konvention: .../images/<…>/x.jpg -> .../labels/<…>/x.txt"""
    parts = list(img.parts)
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def split_stats(yaml_path: Path, split: str) -> dict:
    cfg = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    names = _names(cfg)
    images = list_images(yaml_path, split)
    missing = [p for p in images if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} Bilder aus {Path(yaml_path).name}/{split} fehlen, z. B. {missing[0]}")
    counts = {n: 0 for n in names.values()}
    empty = 0
    for img in images:
        lbl = label_file(img)
        lines = [l for l in (lbl.read_text().splitlines() if lbl.exists() else []) if l.strip()]
        empty += not lines
        for line in lines:
            cls = names.get(int(float(line.split()[0])), line.split()[0])
            counts[cls] = counts.get(cls, 0) + 1
    return {"images": len(images), "unique": len(set(images)), "boxes": sum(counts.values()), "empty": empty,
            "files": frozenset(str(p.resolve()) for p in images),
            "stems": frozenset(p.stem for p in images), "per_class": counts}


def _empty_stats(names: dict) -> dict:
    return {"images": 0, "unique": 0, "boxes": 0, "empty": 0, "files": frozenset(), "stems": frozenset(),
            "per_class": {n: 0 for n in names.values()}}


# ----------------------------------------------------------------------------------------------
# Versionen
# ----------------------------------------------------------------------------------------------
def dvc_version(dvc_files: list[Path]) -> tuple[str, str]:
    """(kurz, voll) – Hash der Daten aus den .dvc-Dateien; mehrere Dateien werden kombiniert."""
    if not dvc_files:
        return "unversioniert", ""
    md5s = []
    for f in sorted(Path(f) for f in dvc_files):
        outs = yaml.safe_load(f.read_text())["outs"]
        md5s += [o["md5"].removesuffix(".dir") for o in outs]
    full = md5s[0] if len(md5s) == 1 else hashlib.md5("".join(md5s).encode()).hexdigest()
    return full[:8], full


def _git(root: Path, *args: str) -> str:
    try:
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return r.stdout.strip()
    except OSError:
        return ""


def _environment_params() -> dict:
    """Versionen, mit denen trainiert wurde (Teil der "Modellversion")."""
    import torch
    import ultralytics
    return {"ultralytics_version": ultralytics.__version__, "torch_version": torch.__version__}


def _augmentation_params(train_args: dict) -> dict:
    """Wirksame Augmentation-Einstellungen: Ultralytics-Standardwerte, überschrieben durch train_args."""
    from ultralytics.cfg import get_cfg
    cfg = get_cfg(overrides={k: v for k, v in train_args.items() if k != "device"})
    return {f"aug_{k}": getattr(cfg, k) for k in AUG_KEYS if hasattr(cfg, k)}


def metric_name(name: str) -> str:
    """'metrics/mAP50-95(B)' -> 'metrics/mAP50-95'; nur in MLflow erlaubte Zeichen."""
    name = str(name).strip().replace("(B)", "")
    return re.sub(r"[^\w\-. /:]", "_", name)


# ----------------------------------------------------------------------------------------------
# Tracker
# ----------------------------------------------------------------------------------------------
class Tracker:
    """Trainiert geplante Runs mit Ultralytics und protokolliert sie in einem MLflow-Experiment."""

    def __init__(self, project_root: Path, mlflow_experiment: str, *,
                 runs_dir: Path | None = None, weights_dir: Path | None = None,
                 tracking_uri: str | None = None, artifact_root: Path | None = None,
                 log_model: bool = True, extra_tags: dict | None = None):
        import mlflow
        from ultralytics import settings

        self.mlflow = mlflow
        self.root = Path(project_root)
        self.runs_dir = Path(runs_dir or self.root / "runs" / mlflow_experiment)
        self.weights_dir = Path(weights_dir or self.root / "models" / "pretrained")
        self.log_model = log_model
        self.extra_tags = {k: str(v) for k, v in (extra_tags or {}).items()}
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.weights_dir.mkdir(parents=True, exist_ok=True)

        # Ultralytics' eigener MLflow-Callback würde zusätzliche, ungeordnete Runs anlegen
        settings.update({"mlflow": False})

        self.tracking_uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") \
            or f"sqlite:///{(self.root / 'mlflow.db').as_posix()}"
        mlflow.set_tracking_uri(self.tracking_uri)
        exp = mlflow.get_experiment_by_name(mlflow_experiment)
        if exp is None:
            artifact_root = Path(artifact_root or self.root / "mlartifacts")
            self.experiment_id = mlflow.create_experiment(
                mlflow_experiment,
                artifact_location=artifact_root.as_uri() if self.tracking_uri.startswith("sqlite") else None,
                tags={"projekt": self.root.name},
            )
        else:
            self.experiment_id = exp.experiment_id
        mlflow.set_experiment(experiment_id=self.experiment_id)
        self.mlflow_experiment = mlflow_experiment
        self.git_commit = _git(self.root, "rev-parse", "--short", "HEAD") or "unbekannt"
        print(f"✓ MLflow-Experiment '{mlflow_experiment}' (ID {self.experiment_id}) | {self.tracking_uri}")

    # -- Planung ---------------------------------------------------------------------------------
    def plan(self, experiments: list[Experiment], train_args: dict, seeds=(42,)) -> list[PlannedRun]:
        """Berechnet Statistik und Fingerabdruck je Experiment und Seed; trainiert noch nichts."""
        keys = [e.key for e in experiments]
        if len(set(keys)) != len(keys):
            raise ValueError(f"Experiment-Keys müssen eindeutig sein: {keys}")

        stats_cache: dict[str, dict] = {}
        planned = []
        for exp in experiments:
            data = str(Path(exp.data).resolve())
            if (data, exp.train) not in stats_cache:
                va = split_stats(exp.data, "val")
                if exp.train:
                    tr = split_stats(exp.data, "train")
                    overlap = tr["files"] & va["files"]
                    if overlap:
                        raise ValueError(f"Experiment {exp.key}: {len(overlap)} Bilder sind in Train UND Val, "
                                         f"z. B. {sorted(Path(f).name for f in overlap)[:3]}")
                else:
                    tr = _empty_stats(_names(yaml.safe_load(Path(exp.data).read_text(encoding="utf-8"))))
                stats_cache[(data, exp.train)] = {"train": tr, "val": va}
            stats = stats_cache[(data, exp.train)]
            short, full = dvc_version(exp.dvc_files)
            for seed in (seeds if exp.train else list(seeds)[:1]):    # Auswertung hängt nicht vom Seed ab
                args = {**train_args, **exp.train_args, "seed": seed}
                hashed_args = {k: v for k, v in args.items() if k not in _HASH_IGNORED_ARGS}
                if not exp.train:
                    hashed_args = {"imgsz": args.get("imgsz", 640)}
                payload = {
                    "experiment": exp.key, "weights": exp.weights, "model_type": exp.model_type,
                    "seed": seed if exp.train else None, "data_md5": full, "params": exp.params,
                    "train": exp.train, "class_names": exp.class_names, "train_args": hashed_args,
                }
                h = hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:12]
                name = f"{exp.name}_seed{seed}" if exp.train else exp.name
                planned.append(PlannedRun(exp, seed, name, h, args, short, full, stats))

        val_sets = {p.stats["val"]["stems"] for p in planned}
        if len(val_sets) > 1:
            print("⚠ Die Experimente haben unterschiedliche Validierungs-Sets – Metriken sind nicht direkt vergleichbar.")
        if any(p.data_version == "unversioniert" for p in planned):
            print("⚠ Mindestens ein Experiment hat keine dvc_files – die Datensatzversion wird nicht erfasst.")
        for p in planned:
            train_info = f"{p.stats['train']['images']:6} Train" if p.experiment.train else "  nur Auswertung"
            print(f"  {p.run_name:40} {train_info} / {p.stats['val']['images']:5} Val | "
                  f"Daten {p.data_version} | config_hash={p.config_hash}")
        return planned

    @staticmethod
    def overview(planned: list[PlannedRun]) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Tabellen: Bilder/Boxen je Experiment und Boxen je Klasse."""
        seen = {}
        for p in planned:
            seen.setdefault(p.experiment.key, p)
        overview = pd.DataFrame({k: {
            "Trainingsbilder": p.stats["train"]["images"],
            "davon verschiedene Bilder": p.stats["train"]["unique"],
            "Trainingsboxen": p.stats["train"]["boxes"],
            "davon ohne Box (Hintergrund)": p.stats["train"]["empty"],
            "Validierungsbilder": p.stats["val"]["images"],
            "Validierungsboxen": p.stats["val"]["boxes"],
        } for k, p in seen.items()})
        classes = pd.DataFrame({f"Train {k}": p.stats["train"]["per_class"]
                                for k, p in seen.items() if p.experiment.train})
        if len({p.stats["val"]["stems"] for p in seen.values()}) == 1:
            ref = next((p for p in seen.values() if p.experiment.train), next(iter(seen.values())))
            classes["Val"] = pd.Series(ref.stats["val"]["per_class"])
        else:
            for k, p in seen.items():
                classes[f"Val {k}"] = pd.Series(p.stats["val"]["per_class"])
        classes = classes.loc[(classes.fillna(0) != 0).any(axis=1)]   # Klassen ohne eine einzige Box ausblenden
        return overview, classes

    # -- Training --------------------------------------------------------------------------------
    def run(self, planned: list[PlannedRun], retrain: bool = False) -> None:
        for p in planned:
            if not retrain:
                done = self._latest_run(p, "attributes.status = 'FINISHED'")
                if done is not None:
                    print(f"↷ {p.run_name}: fertiger Run vorhanden ({done['run_id'][:8]}), übersprungen")
                    continue
                resume = self._resume_state(p) if p.experiment.train else None
            else:
                resume = None
            if resume is None:
                self._close_stale_runs(p)
            self._train(p, resume)

    def _close_stale_runs(self, p: PlannedRun) -> None:
        """Abgebrochene Runs dieser Konfiguration, die nicht fortgesetzt werden können, als FAILED markieren
        (nach einem Kernel-Absturz bleiben sie sonst dauerhaft auf RUNNING)."""
        client = self.mlflow.tracking.MlflowClient()
        stale = self.mlflow.search_runs(
            experiment_ids=[self.experiment_id],
            filter_string=f"tags.config_hash = '{p.config_hash}' and attributes.status = 'RUNNING'",
        )
        for run_id in stale.get("run_id", []):
            client.set_terminated(run_id, status="FAILED")
            print(f"  alter, abgebrochener Run {run_id[:8]} als FAILED markiert")

    def _latest_run(self, p: PlannedRun, status_filter: str):
        runs = self.mlflow.search_runs(
            experiment_ids=[self.experiment_id],
            filter_string=f"tags.config_hash = '{p.config_hash}' and {status_filter}",
            order_by=["attributes.start_time DESC"], max_results=1,
        )
        return None if runs.empty else runs.iloc[0]

    def _resume_state(self, p: PlannedRun):
        """(run_id, Modus) für einen abgebrochenen Run, der fortgesetzt werden kann – sonst None."""
        import torch

        old = self._latest_run(p, "attributes.status != 'FINISHED'")
        run_dir = self.runs_dir / p.run_name
        last = run_dir / "weights" / "last.pt"
        marker = run_dir / "config_hash.txt"       # schützt davor, Gewichte einer anderen Konfiguration fortzusetzen
        if old is None or not last.exists() or not marker.exists() or marker.read_text().strip() != p.config_hash:
            return None
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
        saved = ckpt.get("train_args", {})
        if any(saved.get(k) != p.train_args.get(k) for k in ("epochs", "imgsz", "seed")):
            return None
        mode = "finalize" if ckpt.get("epoch", -1) == -1 else "resume"
        return old["run_id"], mode

    def _model_class(self, model_type: str):
        from ultralytics import RTDETR, YOLO
        try:
            return {"yolo": YOLO, "rtdetr": RTDETR}[model_type]
        except KeyError:
            raise ValueError(f"Unbekannter model_type '{model_type}' (erlaubt: yolo, rtdetr)") from None

    def _weights_path(self, weights: str) -> str:
        w = Path(weights)
        return str(w if w.is_absolute() or w.exists() else self.weights_dir / w)  # lädt beim 1. Mal herunter

    def _train(self, p: PlannedRun, resume) -> None:
        mlflow, exp = self.mlflow, p.experiment
        Model = self._model_class(exp.model_type)
        run_dir = self.runs_dir / p.run_name
        stats = p.stats

        run_id, mode = resume if resume else (None, "new" if exp.train else "evaluate")
        label = {"new": "▶ Trainiere", "resume": "↻ Setze fort", "finalize": "✓ Werte aus",
                 "evaluate": "◆ Werte aus (ohne Training)"}[mode]
        print(f"{label} {p.run_name}: {stats['train']['images']} Trainings- / {stats['val']['images']} Validierungsbilder")
        # nur ausgewertete Modelle: keine Trainingsparameter loggen, die gar nicht verwendet wurden
        logged_args = p.train_args if exp.train else {"epochs": 0, "imgsz": p.train_args.get("imgsz", 640)}

        with mlflow.start_run(run_id=run_id, run_name=None if run_id else p.run_name) as run:
            if mode in ("new", "evaluate"):
                mlflow.set_tags({
                    "experiment": exp.key, "experiment_name": exp.name,
                    "mlflow.note.content": exp.description, "config_hash": p.config_hash,
                    "git_commit": self.git_commit,
                    "git_dirty": str(bool(_git(self.root, "status", "--porcelain", "--", *map(str, exp.dvc_files)))),
                    "data_version": p.data_version, "model": exp.weights,
                    **self.extra_tags, **{k: str(v) for k, v in exp.tags.items()},
                })
                fraction = float(p.train_args.get("fraction", 1.0))
                mlflow.log_params({
                    "experiment_description": exp.description,
                    "base_model": exp.weights,
                    "model_type": exp.model_type,
                    "data_yaml": Path(exp.data).name,
                    "dataset_version": p.data_version,
                    "dataset_md5": p.data_md5,
                    "dvc_files": ",".join(Path(f).name for f in exp.dvc_files) or "-",
                    "train_images": round(stats["train"]["images"] * fraction),
                    "train_images_total": stats["train"]["images"],
                    "train_images_unique": stats["train"]["unique"],
                    "val_images": stats["val"]["images"],
                    "train_boxes": stats["train"]["boxes"],
                    "val_boxes": stats["val"]["boxes"],
                    "train_images_empty": stats["train"]["empty"],
                    **{f"train_boxes_{metric_name(c)}": n for c, n in stats["train"]["per_class"].items()},
                    **exp.params,
                    **logged_args,
                    **_environment_params(),
                    **(_augmentation_params(p.train_args) if exp.train else {}),
                })
            else:
                mlflow.set_tag("resumed", "true")

            if mode in ("new", "resume"):
                offset = self._last_metric(run.info.run_id, "elapsed_s")
                logger = _EpochLogger(mlflow, offset)
                if mode == "resume":
                    model = Model(str(run_dir / "weights" / "last.pt"))
                    model.add_callback("on_fit_epoch_end", logger)
                    model.train(resume=True)
                else:
                    run_dir.mkdir(parents=True, exist_ok=True)
                    (run_dir / "config_hash.txt").write_text(p.config_hash)
                    model = Model(self._weights_path(exp.weights))
                    model.add_callback("on_fit_epoch_end", logger)
                    model.train(data=str(exp.data), project=str(self.runs_dir), name=p.run_name,
                                exist_ok=True, **p.train_args)
                run_dir = Path(model.trainer.save_dir)
            train_seconds = self._last_metric(run.info.run_id, "elapsed_s")

            if exp.train:
                history = pd.read_csv(run_dir / "results.csv")
                final, per_class = self._evaluate(p, run_dir / "weights" / "best.pt")
                epochs = int(p.train_args.get("epochs", len(history)))
                train_metrics = {"epochs_trained": len(history), "early_stopped": float(len(history) < epochs)}
            else:
                history = []
                final, per_class = self._evaluate(p, Path(self._weights_path(exp.weights)), plots_dir=run_dir)
                train_metrics = {"epochs_trained": 0}
            mlflow.log_metrics({
                **final,
                "training_time_s": train_seconds,
                "training_time_min": train_seconds / 60,
                **train_metrics,
                **{f"class/{metric_name(r.klasse)}/mAP50": r.mAP50 for r in per_class.itertuples()},
            })
            self._log_artifacts(p, run_dir, per_class)

        print(f"✓ {p.run_name}: mAP50={final['mAP50']:.3f} | mAP50-95={final['mAP50-95']:.3f} | "
              f"{len(history)} Epochen | {train_seconds / 60:.1f} min | Run {run.info.run_id[:8]}")

    def _last_metric(self, run_id: str, key: str) -> float:
        hist = self.mlflow.tracking.MlflowClient().get_metric_history(run_id, key)
        return max((m.value for m in hist), default=0.0)

    def _evaluate(self, p: PlannedRun, best_pt: Path, plots_dir: Path | None = None):
        """Finale Auswertung auf dem Val-Split. Mit plots_dir entstehen dort Confusion Matrix und
        PR-Kurven (für Modelle ohne Training, bei denen es keine Trainingsdiagramme gibt)."""
        args = p.train_args
        out = plots_dir or self.runs_dir / f"{p.run_name}_val"
        m = self._model_class(p.experiment.model_type)(str(best_pt)).val(
            data=str(p.experiment.data), split="val", imgsz=args.get("imgsz", 640), batch=args.get("batch", 16),
            device=args.get("device"), project=str(out.parent), name=out.name,
            exist_ok=True, plots=plots_dir is not None, verbose=False,
        )
        rename = p.experiment.class_names
        final = {"precision": float(m.box.mp), "recall": float(m.box.mr),
                 "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map)}
        per_class = pd.DataFrame([
            {"klasse": rename.get(m.names[int(c)], m.names[int(c)]),
             "precision": float(m.box.p[i]), "recall": float(m.box.r[i]),
             "mAP50": float(m.box.ap50[i]), "mAP50-95": float(m.box.ap[i])}
            for i, c in enumerate(m.box.ap_class_index)
        ], columns=["klasse", "precision", "recall", "mAP50", "mAP50-95"])
        return final, per_class

    def _log_artifacts(self, p: PlannedRun, run_dir: Path, per_class: pd.DataFrame) -> None:
        mlflow = self.mlflow
        for pattern in ("*.png", "*.jpg"):          # results.png, confusion_matrix*.png, PR-Kurven, Batches
            for f in sorted(run_dir.glob(pattern)):
                mlflow.log_artifact(str(f), "plots")
        for name in ("results.csv", "args.yaml"):
            if (run_dir / name).exists():
                mlflow.log_artifact(str(run_dir / name), "training")
        if self.log_model and p.experiment.train and (run_dir / "weights" / "best.pt").exists():
            mlflow.log_artifact(str(run_dir / "weights" / "best.pt"), "model")

        per_class_csv = run_dir / "per_class_metrics.csv"
        per_class.to_csv(per_class_csv, index=False)
        mlflow.log_artifact(str(per_class_csv), "evaluation")

        data_yaml = Path(p.experiment.data)
        mlflow.log_artifact(str(data_yaml), "dataset")
        cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
        for split in ("train", "val"):                # Bildlisten (Ordner wie bei KITTI werden nicht kopiert)
            for entry in (cfg[split] if isinstance(cfg[split], list) else [cfg[split]]):
                f = Path(entry) if Path(entry).is_absolute() else Path(cfg.get("path") or data_yaml.parent) / entry
                if f.is_file() and f.suffix == ".txt":
                    mlflow.log_artifact(str(f), "dataset")
        for f in p.experiment.artifacts:
            mlflow.log_artifact(str(f), "dataset")

    # -- Auswertung ------------------------------------------------------------------------------
    def results(self, planned: list[PlannedRun]) -> pd.DataFrame:
        """Neuester fertiger MLflow-Run je geplanter Konfiguration."""
        runs = self.mlflow.search_runs(experiment_ids=[self.experiment_id],
                                       filter_string="attributes.status = 'FINISHED'")
        if runs.empty:
            raise RuntimeError("Keine fertigen Runs gefunden – erst tracker.run(plan) ausführen.")
        runs = runs[runs["tags.config_hash"].isin({p.config_hash for p in planned})]
        if runs.empty:
            raise RuntimeError("Keine fertigen Runs zur aktuellen Konfiguration – erst tracker.run(plan) ausführen.")
        return runs.sort_values("start_time").groupby("tags.config_hash").tail(1)

    ROWS = {
        "Modell": "params.base_model",
        "Precision": "metrics.precision",
        "Recall": "metrics.recall",
        "mAP50": "metrics.mAP50",
        "mAP50-95": "metrics.mAP50-95",
        "Training Time (min)": "metrics.training_time_min",
        "Epochen (trainiert)": "metrics.epochs_trained",
        "Epochen (max.)": "params.epochs",
        "Trainingsbilder": "params.train_images",
        "davon verschiedene Bilder": "params.train_images_unique",
        "Validierungsbilder": "params.val_images",
        "Datensatzversion": "params.dataset_version",
        "Anzahl Runs (Seeds)": None,
    }
    TEXT_ROWS = {"Modell", "Datensatzversion"}
    INT_ROWS = {"Epochen (trainiert)", "Epochen (max.)", "Trainingsbilder", "davon verschiedene Bilder",
                "Validierungsbilder"}

    def means(self, planned: list[PlannedRun]) -> pd.DataFrame:
        """Mittelwert der numerischen Metriken je Experiment (Zeilen in Reihenfolge des Plans)."""
        runs = self.results(planned)
        cols = [c for c in runs.columns if c.startswith("metrics.")]
        order = [k for k in dict.fromkeys(p.experiment.key for p in planned) if k in set(runs["tags.experiment"])]
        return runs.groupby("tags.experiment")[cols].mean().loc[order]

    def compare(self, planned: list[PlannedRun], baseline: str | None = None,
                save_as: Path | None = None, pairs: list[tuple[str, str]] | None = None) -> pd.DataFrame:
        """Vergleichstabelle aus MLflow.

        Δ-Spalten: für jedes Paar (x, y) in `pairs` die Differenz x − y; ohne `pairs` jedes Experiment
        gegenüber `baseline` (Standard: erstes Experiment).
        """
        runs = self.results(planned)
        means = self.means(planned)
        keys = list(means.index)
        baseline = baseline or keys[0]
        if pairs is None:
            pairs = [(k, baseline) for k in keys if k != baseline]
        pairs = [(x, y) for x, y in pairs if x in keys and y in keys]   # Paare ohne fertige Runs weglassen

        def summarize(group: pd.DataFrame) -> dict:
            out = {}
            for label, col in self.ROWS.items():
                if col is None:
                    out[label] = len(group)
                elif col not in group:
                    out[label] = ""
                elif label in self.TEXT_ROWS:
                    out[label] = ", ".join(sorted(set(group[col].astype(str))))
                else:
                    v = pd.to_numeric(group[col], errors="coerce")
                    if v.isna().all():
                        out[label] = ""
                    elif label in self.INT_ROWS:
                        out[label] = int(v.mean())
                    elif len(v) > 1:
                        out[label] = f"{v.mean():.3f} ± {v.std():.3f}"
                    else:
                        out[label] = round(float(v.mean()), 3)
            return out

        groups = dict(tuple(runs.groupby("tags.experiment")))
        table = pd.DataFrame({k: summarize(groups[k]) for k in keys})
        for k, ref in pairs:
            delta = means.loc[k] - means.loc[ref]
            table[f"Δ ({k} − {ref})"] = [
                f"{delta[c]:+.3f}" if c and c.startswith("metrics.") and c in delta.index else ""
                for c in self.ROWS.values()]
        if save_as:
            Path(save_as).parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(save_as)
        return table

    def plot(self, planned: list[PlannedRun], save_as: Path | None = None):
        """Kernmetriken je Experiment und mAP50 je Klasse."""
        import matplotlib.pyplot as plt

        means = self.means(planned)
        core = means[[f"metrics.{m}" for m in ("precision", "recall", "mAP50", "mAP50-95")]]
        core = core.rename(columns=lambda c: c.removeprefix("metrics."))
        class_cols = [c for c in means.columns if c.startswith("metrics.class/") and c.endswith("/mAP50")]
        per_class = means[class_cols].rename(columns=lambda c: c.removeprefix("metrics.class/").removesuffix("/mAP50"))

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        core.T.plot.bar(ax=axes[0], rot=0)
        axes[0].set_title("Kernmetriken auf dem Val-Set (best.pt)")
        for container in axes[0].containers:
            axes[0].bar_label(container, fmt="%.2f", fontsize=8)
        per_class.T.sort_index().plot.bar(ax=axes[1], rot=30)
        axes[1].set_title("mAP50 je Klasse")
        for ax in axes:
            ax.set_ylim(0, 1)
            ax.legend(title="Experiment")
        fig.tight_layout()
        if save_as:
            Path(save_as).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_as, dpi=150)
            per_class.T.sort_index().to_csv(Path(save_as).with_name("map50_je_klasse.csv"))
        return fig


    def promote(self, planned: list[PlannedRun], model_name: str, metric: str = "mAP50-95",
                alias: str = "production", experiment: str | None = None) -> dict:
        """Registriert das beste trainierte Modell in der MLflow-Modellverwaltung und setzt den Alias.

        Gewählt wird das Experiment mit dem höchsten Mittelwert von `metric` über die Seeds (oder das
        angegebene `experiment`), davon der Run mit dem besten Wert. Ein bereits registrierter Run wird
        wiederverwendet, statt eine neue Version anzulegen. Laden: models:/<model_name>@<alias>
        """
        runs = self.results(planned)
        trained = {p.config_hash for p in planned if p.experiment.train}
        runs = runs[runs["tags.config_hash"].isin(trained)]
        if runs.empty:
            raise RuntimeError("Keine fertig trainierten Runs gefunden.")
        col = f"metrics.{metric}"
        means = runs.groupby("tags.experiment")[col].mean()
        key = experiment or means.idxmax()
        run = runs[runs["tags.experiment"] == key].sort_values(col, ascending=False).iloc[0]

        client = self.mlflow.tracking.MlflowClient()
        try:
            client.get_registered_model(model_name)
        except Exception:
            client.create_registered_model(model_name, description=f"Bestes Modell aus MLflow-Experiment "
                                                                   f"'{self.mlflow_experiment}' nach {metric}")
        existing = [v for v in client.search_model_versions(f"name = '{model_name}'") if v.run_id == run["run_id"]]
        if existing:
            version = existing[0]
        else:
            version = client.create_model_version(
                name=model_name, source=f"{run['artifact_uri']}/model", run_id=run["run_id"],
                tags={"experiment": key, metric: f"{run[col]:.4f}", "dataset_version": str(run["params.dataset_version"])},
                description=f"Experiment {key}: {run['tags.mlflow.runName']} ({metric} {run[col]:.3f})",
            )
        client.set_registered_model_alias(model_name, alias, version.version)
        info = {"model_name": model_name, "alias": alias, "version": version.version, "experiment": key,
                "run_name": run["tags.mlflow.runName"], "run_id": run["run_id"], metric: float(run[col]),
                f"{metric} (Mittel)": float(means[key]), "uri": f"models:/{model_name}@{alias}"}
        print(f"✓ {model_name} v{version.version} = Experiment {key} ({run['tags.mlflow.runName']}, "
              f"{metric} {run[col]:.3f}) → Alias '{alias}'")
        print(f"  Laden: mlflow.artifacts.download_artifacts('models:/{model_name}@{alias}')")
        return info

    def run_id(self, p: PlannedRun) -> str:
        """MLflow-Run-ID des neuesten fertigen Runs einer geplanten Konfiguration."""
        run = self._latest_run(p, "attributes.status = 'FINISHED'")
        if run is None:
            raise RuntimeError(f"{p.run_name}: kein fertiger Run – erst tracker.run(plan) ausführen.")
        return run["run_id"]

    def best_weights(self, p: PlannedRun) -> Path:
        """best.pt eines fertigen Runs: aus runs/, falls dort noch von genau dieser Konfiguration vorhanden,
        sonst aus den MLflow-Artefakten (z. B. nach einem Neustart von Colab mit importiertem MLflow-Export)."""
        run_dir = self.runs_dir / p.run_name
        local, marker = run_dir / "weights" / "best.pt", run_dir / "config_hash.txt"
        if local.exists() and marker.exists() and marker.read_text().strip() == p.config_hash:
            return local
        path = self.mlflow.artifacts.download_artifacts(run_id=self.run_id(p), artifact_path="model/best.pt",
                                                       dst_path=str(run_dir / "aus_mlflow"))
        return Path(path)


# ----------------------------------------------------------------------------------------------
# Data Leakage: fast identische Bilder zwischen Training und Validierung
# ----------------------------------------------------------------------------------------------
def _dhash(path: Path, size: int = 16, mirror: bool = False):
    """Difference-Hash: Graustufen, (size+1)×size Pixel, Vergleich benachbarter Pixel -> size² Bits."""
    import numpy as np
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im = ImageOps.mirror(im) if mirror else im
        g = np.asarray(im.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    return np.packbits((g[:, 1:] > g[:, :-1]).ravel())


def near_duplicates(train_images: list[Path], val_images: list[Path], max_distance: int = 20,
                    check_mirrored: bool = True) -> "pd.DataFrame":
    """Für jedes Val-Bild das ähnlichste Trainingsbild (Hamming-Abstand der 256-Bit-dHashes).

    Abstand 0 = praktisch identisch, < ca. 20 = fast gleiche Szene (z. B. benachbarte Frames einer
    Fahrsequenz), zufällige verschiedene Bilder liegen um 128. `verdacht` markiert Abstände
    <= max_distance. Mit check_mirrored werden auch horizontal gespiegelte Kopien erkannt.
    Ein Heuristik-Werkzeug: Verdachtsfälle immer im Bild ansehen.
    """
    import numpy as np
    train_images = sorted(set(map(Path, train_images)))
    val_images = list(dict.fromkeys(map(Path, val_images)))
    th = np.stack([_dhash(p) for p in train_images])
    rows = []
    for v in val_images:
        d = np.unpackbits(np.bitwise_xor(th, _dhash(v)), axis=1).sum(axis=1)
        mirrored = False
        if check_mirrored:
            dm = np.unpackbits(np.bitwise_xor(th, _dhash(v, mirror=True)), axis=1).sum(axis=1)
            mirrored = bool(dm.min() < d.min())
            d = np.minimum(d, dm)
        i = int(d.argmin())
        rows.append({"val_bild": v.name, "naechstes_trainingsbild": train_images[i].name,
                     "abstand": int(d[i]), "gespiegelt": mirrored, "verdacht": bool(d[i] <= max_distance),
                     "val_pfad": str(v), "train_pfad": str(train_images[i])})
    return pd.DataFrame(rows).sort_values("abstand").reset_index(drop=True)


_TIMESTAMP = re.compile(r"(?:(\d{4})-(\d{2})-(\d{2})\D+)?(\d{1,2})h(\d{2})m(\d{2})s")


def frame_time(name: str):
    """Zeitstempel aus Video-Standbildern wie 'vlcsnap-2026-11-20-14h32m09s123' -> (Datum, Sekunden).

    None, wenn der Name keinen Zeitstempel enthält. Ohne Datum gilt "" als Datum.
    """
    m = _TIMESTAMP.search(name)
    if not m:
        return None
    y, mo, d, h, mi, sec = m.groups()
    return (f"{y}-{mo}-{d}" if y else ""), int(h) * 3600 + int(mi) * 60 + int(sec)


def time_neighbors(train_names: list[str], val_names: list[str]) -> "pd.DataFrame":
    """Für jedes Val-Bild mit Zeitstempel das zeitlich nächste Trainingsbild desselben Tages.

    Spalten: val_bild, zeit_partner, zeitabstand_s (NaN, wenn kein Zeitstempel oder kein Partner).
    """
    train = [(n, frame_time(n)) for n in train_names]
    train = [(n, t) for n, t in train if t]
    rows = []
    for v in val_names:
        tv = frame_time(v)
        cands = [(abs(t[1] - tv[1]), n) for n, t in train if tv and t[0] == tv[0]]
        gap, partner = min(cands) if cands else (float("nan"), None)
        rows.append({"val_bild": v, "zeit_partner": partner, "zeitabstand_s": gap})
    return pd.DataFrame(rows)


def plot_pairs(pairs: "pd.DataFrame", n: int = 4, save_as: Path | None = None):
    """Die n ähnlichsten Paare (Val | nächstes Trainingsbild) nebeneinander."""
    import matplotlib.pyplot as plt
    from PIL import Image
    top = pairs.head(n)
    fig, axes = plt.subplots(len(top), 2, figsize=(10, 2.6 * len(top)), squeeze=False)
    for row, (_, r) in zip(axes, top.iterrows()):
        for ax, path, title in ((row[0], r.val_pfad, f"Val: {r.val_bild}"),
                                (row[1], r.train_pfad, f"Train: {r.naechstes_trainingsbild} (Abstand {r.abstand})")):
            with Image.open(path) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    if save_as:
        Path(save_as).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_as, dpi=120)
    return fig


class _EpochLogger:
    """Ultralytics-Callback: schreibt nach jeder Epoche Verluste, Metriken und Lernraten nach MLflow."""

    def __init__(self, mlflow, offset_s: float = 0.0):
        self.mlflow = mlflow
        self.offset = offset_s
        self.t0 = time.perf_counter()

    def __call__(self, trainer) -> None:
        step = trainer.epoch + 1
        # final_eval() ruft denselben Callback noch einmal (Epoche + 1) für best.pt auf –
        # diese Werte loggt der Tracker separat als finale Metriken.
        csv = Path(trainer.csv)
        rows = max(sum(1 for _ in csv.open()) - 1, 0) if csv.exists() else 0
        if step > rows:
            return
        values = {**trainer.label_loss_items(trainer.tloss, prefix="train"),
                  **(trainer.metrics or {}), **(trainer.lr or {})}
        metrics = {}
        for k, v in values.items():
            try:
                metrics[metric_name(k)] = float(v)
            except (TypeError, ValueError):
                pass
        metrics["elapsed_s"] = self.offset + time.perf_counter() - self.t0
        self.mlflow.log_metrics(metrics, step=step)
