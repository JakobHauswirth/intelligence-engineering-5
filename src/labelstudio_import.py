"""Geprüfte Labels aus Label-Studio-Exporten (JSON) in data/daimler_large übernehmen.

Aufruf (im Projekt-Root, zuerst ohne --write als Probelauf):
    python -m src.labelstudio_import Jakob=label_exports/export_Jakob.json Sven=label_exports/fertig_Sven.json \
        Navin=label_exports/labeln_Navin_fertig.json
    python -m src.labelstudio_import ... --write

Was passiert:
- Je Aufgabe zählt die letzte nicht abgebrochene Annotation. Klassen werden über den NAMEN aus classes.txt zugeordnet,
  Bildnamen über das Feld data.bild (Fallback: Dateiname aus data.image / file_upload ohne Label-Studio-Präfix).
- Prüfungen vor dem Schreiben: Bild im Datensatz? Bild in mehreren Exporten? Unbekannte Klasse? Box außerhalb des
  Bildes, gedreht oder ohne Fläche? Bild schon früher geprüft?
- Mit --write: labels/<bild>.txt überschreiben, meta.csv ergänzen (label_status = geprüft, labeler, label_export,
  label_datum, boxen), schlanke Kopie jedes Exports ohne eingebettete Bilder nach labelstudio/export_<Name>.json.
- Bericht je Labeler und Split sowie Bilanz der Lehrer-Vorschläge (übernommen, angepasst, Klasse geändert,
  gelöscht, ergänzt) nach results/labeling/.

Danach (eine Person): dvc add data/daimler_large → dvc push → git add data/daimler_large.dvc results/labeling → commit.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

LS_PREFIX = re.compile(r"^[0-9a-f]{8}-")


def image_name(task: dict) -> str:
    data = task.get("data", {})
    if data.get("bild"):
        return Path(str(data["bild"])).name
    src = str(data.get("image", ""))
    if src and not src.startswith("data:"):
        return LS_PREFIX.sub("", Path(src.split("?d=")[-1]).name)
    if task.get("file_upload"):
        return LS_PREFIX.sub("", Path(str(task["file_upload"])).name)
    raise ValueError(f"Aufgabe {task.get('id')}: kein Bildname gefunden (weder data.bild noch data.image)")


def final_annotation(task: dict) -> dict | None:
    anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    return anns[-1] if anns else None


def boxes(result: list[dict]) -> list[dict]:
    return [r for r in result if r.get("type") == "rectanglelabels"]


def task_predictions(folders: set[Path]) -> dict[str, list[dict]]:
    """Lehrer-Vorschläge aus allen JSON-Dateien der Export-Ordner (Aufgabendateien labeln_*.json enthalten sie
    vollständig; im Label-Studio-Export stehen unter predictions oft nur IDs)."""
    out: dict[str, list[dict]] = {}
    for folder in folders:
        for f in sorted(folder.glob("*.json")):
            try:
                tasks = json.loads(f.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            for t in tasks if isinstance(tasks, list) else []:
                preds = [p for p in t.get("predictions", []) if isinstance(p, dict) and p.get("result")]
                if preds:
                    try:
                        out.setdefault(image_name(t), boxes(preds[-1]["result"]))
                    except ValueError:
                        pass
    return out


def prediction_boxes(task: dict, ann: dict, fallback: dict[str, list[dict]]) -> list[dict] | None:
    """Vorschläge, von denen die Annotation ausging – None, wenn sich das nicht feststellen lässt."""
    p = ann.get("prediction")
    if isinstance(p, dict) and p.get("result"):
        return boxes(p["result"])
    preds = [x for x in task.get("predictions", []) if isinstance(x, dict) and x.get("result")]
    if preds:
        return boxes(preds[-1]["result"])
    return fallback.get(image_name(task))


def _iou(a: dict, b: dict) -> float:
    va, vb = a["value"], b["value"]
    x0, y0 = max(va["x"], vb["x"]), max(va["y"], vb["y"])
    x1 = min(va["x"] + va["width"], vb["x"] + vb["width"])
    y1 = min(va["y"] + va["height"], vb["y"] + vb["height"])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = va["width"] * va["height"] + vb["width"] * vb["height"] - inter
    return inter / union if union > 0 else 0.0


def match_predictions(preds: list[dict], final: list[dict]) -> dict[int, dict | None]:
    """Zuordnung Vorschlag → finale Box. Zuerst über die ID (Label Studio übernimmt sie beim Bearbeiten), für
    Boxen mit Herkunft 'prediction…' ohne passende ID ersatzweise über die größte Überlappung."""
    by_id = {r.get("id"): r for r in final}
    match = {i: by_id.get(p.get("id")) for i, p in enumerate(preds)}
    used = {id(r) for r in match.values() if r is not None}
    open_final = [r for r in final if id(r) not in used and str(r.get("origin", "")).startswith("prediction")]
    for i, p in enumerate(preds):
        if match[i] is None and open_final:
            best = max(open_final, key=lambda r: _iou(p, r))
            if _iou(p, best) >= 0.3:
                match[i] = best
                open_final.remove(best)
    return match


def to_yolo(r: dict, class_id: dict[str, int]) -> tuple[int, float, float, float, float]:
    v = r["value"]
    x0, y0 = max(0.0, v["x"] / 100), max(0.0, v["y"] / 100)
    x1, y1 = min(1.0, (v["x"] + v["width"]) / 100), min(1.0, (v["y"] + v["height"]) / 100)
    return class_id[v["rectanglelabels"][0]], (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("exports", nargs="+", help="Name=Pfad zum Label-Studio-JSON-Export, z. B. Jakob=label_exports/export_Jakob.json")
    ap.add_argument("--data", default="data/daimler_large", help="Datensatzordner (Standard: data/daimler_large)")
    ap.add_argument("--results", default="results/labeling", help="Ordner für den Bericht")
    ap.add_argument("--write", action="store_true", help="Labels und meta.csv wirklich schreiben (sonst nur Probelauf)")
    ap.add_argument("--allow-recheck", action="store_true",
                    help="Bilder überschreiben, die früher schon als geprüft markiert wurden")
    args = ap.parse_args(argv)

    data = Path(args.data)
    classes = [c.strip() for c in (data / "classes.txt").read_text(encoding="utf-8").splitlines() if c.strip()]
    class_id = {c: i for i, c in enumerate(classes)}
    meta = pd.read_csv(data / "meta.csv")
    known = dict(zip(meta["bild"], meta.index))

    plan, problems, bilanz = {}, [], []
    seen: dict[str, str] = {}
    exports = {}
    fallback = task_predictions({Path(s.split("=", 1)[1]).parent for s in args.exports if "=" in s})
    for spec in args.exports:
        if "=" not in spec:
            ap.error(f"'{spec}': bitte als Name=Pfad angeben")
        labeler, path = spec.split("=", 1)
        tasks = json.loads(Path(path).read_text(encoding="utf-8"))
        exports[labeler] = (Path(path), tasks)
        for t in tasks:
            name = image_name(t)
            ann = final_annotation(t)
            if ann is None:
                problems.append((labeler, name, "keine (fertige) Annotation – übersprungen"))
                continue
            if name not in known:
                problems.append((labeler, name, "FEHLER: Bild nicht in meta.csv"))
                continue
            if name in seen:
                problems.append((labeler, name, f"FEHLER: auch von {seen[name]} gelabelt"))
                continue
            seen[name] = labeler
            row = meta.loc[known[name]]
            if row.get("label_status") == "geprüft" and not args.allow_recheck:
                problems.append((labeler, name, "FEHLER: schon früher geprüft (--allow-recheck zum Überschreiben)"))
                continue
            final = boxes(ann.get("result", []))
            lines = []
            for r in final:
                lab = r["value"]["rectanglelabels"][0]
                if lab not in class_id:
                    problems.append((labeler, name, f"FEHLER: unbekannte Klasse '{lab}'"))
                    break
                if abs(r["value"].get("rotation", 0) or 0) > 0.5:
                    problems.append((labeler, name, "Hinweis: gedrehte Box – als achsenparallel übernommen"))
                c, cx, cy, w, h = to_yolo(r, class_id)
                if w <= 0 or h <= 0:
                    problems.append((labeler, name, "Hinweis: Box ohne Fläche verworfen"))
                    continue
                lines.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            else:
                plan[name] = {"labeler": labeler, "lines": lines, "datum": str(ann.get("created_at", ""))[:10],
                              "export": f"export_{labeler}.json", "split": row["split"]}
                # Bilanz der Lehrer-Vorschläge (nur Auswertung – blockiert die Übernahme nie)
                preds = prediction_boxes(t, ann, fallback)
                if preds is None:
                    if any(str(r.get("origin", "")).startswith("prediction") for r in final):
                        problems.append((labeler, name, "Hinweis: Vorschläge nicht gefunden – Bild fehlt in der Bilanz"))
                    preds = []
                match = match_predictions(preds, final)
                for i, p in enumerate(preds):
                    r, cls = match[i], p["value"]["rectanglelabels"][0]
                    status = ("gelöscht (Fehlalarm)" if r is None else
                              "Klasse geändert" if r["value"]["rectanglelabels"][0] != cls else
                              "angepasst" if r.get("origin") == "prediction-changed" else "übernommen")
                    bilanz.append({"labeler": labeler, "bild": name, "split": row["split"], "klasse": cls,
                                   "neue_klasse": None if r is None else r["value"]["rectanglelabels"][0],
                                   "status": status, "konfidenz": p.get("score")})
                matched = {id(r) for r in match.values() if r is not None}
                bilanz += [{"labeler": labeler, "bild": name, "split": row["split"],
                            "klasse": r["value"]["rectanglelabels"][0], "neue_klasse": r["value"]["rectanglelabels"][0],
                            "status": "ergänzt (übersehen)", "konfidenz": None}
                           for r in final if id(r) not in matched]

    # ---------------------------------------------------------------- Bericht
    errors = [p for p in problems if p[2].startswith("FEHLER")]
    print(f"Datensatz: {data} | Klassen: {classes}")
    übersicht = pd.DataFrame([{"labeler": v["labeler"], "split": v["split"]} for v in plan.values()])
    if not übersicht.empty:
        print("\nÜbernommene Bilder je Labeler und Split:")
        print(pd.crosstab(übersicht.labeler, übersicht.split, margins=True, margins_name="gesamt").to_string())
    bil = pd.DataFrame(bilanz)
    if not bil.empty:
        n_pred = (bil.status != "ergänzt (übersehen)").sum()
        tab = bil.status.value_counts().rename("Boxen").to_frame()
        tab["Anteil an Vorschlägen"] = (tab.Boxen / n_pred).map("{:.0%}".format)
        print(f"\nBilanz der Lehrer-Vorschläge ({n_pred} Vorschläge auf {bil.bild.nunique()} Bildern):")
        print(tab.to_string())
        print("\nJe Klasse (Klasse des Vorschlags bzw. der ergänzten Box):")
        print(pd.crosstab(bil.klasse, bil.status).to_string())
    if problems:
        print(f"\nMeldungen ({len(problems)}):")
        for c, n in Counter(p[2] for p in problems).most_common():
            print(f"  {n}× {c}")
        for p in errors[:10]:
            print("   ", p)
    if errors:
        print(f"\n✗ {len(errors)} Fehler – nichts geschrieben. Bitte zuerst klären.")
        return 1
    if not args.write:
        print(f"\nProbelauf: {len(plan)} Bilder würden übernommen. Zum Schreiben mit --write erneut ausführen.")
        return 0

    # ---------------------------------------------------------------- Schreiben
    lbl_dir, ls_dir, res_dir = data / "labels", data / "labelstudio", Path(args.results)
    ls_dir.mkdir(exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    for col in ("labeler", "label_export", "label_datum"):
        if col not in meta.columns:
            meta[col] = None
        meta[col] = meta[col].astype("object")
    for name, v in plan.items():
        (lbl_dir / f"{Path(name).stem}.txt").write_text("\n".join(v["lines"]), encoding="utf-8")
        meta.loc[known[name], ["label_status", "labeler", "label_export", "label_datum", "boxen"]] = [
            "geprüft", v["labeler"], v["export"], v["datum"], len(v["lines"])]
    meta.to_csv(data / "meta.csv", index=False)
    for labeler, (path, tasks) in exports.items():
        slim = copy.deepcopy(tasks)
        for t in slim:
            if str(t.get("data", {}).get("image", "")).startswith("data:"):
                t["data"]["image"] = f"images/{image_name(t)}"       # eingebettetes Bild entfernen, Verweis behalten
        (ls_dir / f"export_{labeler}.json").write_text(json.dumps(slim, ensure_ascii=False), encoding="utf-8")
    if not bil.empty:
        bil.to_csv(res_dir / "pruefung_lehrer_vorschlaege.csv", index=False)
    status = pd.crosstab(meta.split, meta.label_status)
    status.to_csv(res_dir / "label_status.csv")
    print(f"\n✓ {len(plan)} Bilder übernommen: labels/, meta.csv, {ls_dir}/export_<Name>.json, {res_dir}/")
    print("\nLabel-Status im Datensatz:")
    print(status.to_string())
    print("\nNächste Schritte (eine Person):\n  dvc add data/daimler_large\n  dvc push\n"
          "  git add data/daimler_large.dvc results/labeling\n  git commit -m \"D1: 300 geprüfte Bilder (Runde 2)\"\n  git push")
    return 0


if __name__ == "__main__":
    sys.exit(main())
