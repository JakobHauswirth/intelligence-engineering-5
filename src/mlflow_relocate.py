"""MLflow-Daten von einem anderen Rechner (z. B. Google Colab) lokal anzeigen.

MLflow speichert in mlflow.db, wo die Artefakte liegen – als absoluten Pfad des Rechners, auf dem
trainiert wurde (z. B. /content/intelligence-engineering-5/mlartifacts). Nach dem Herunterladen
findet `mlflow ui` deshalb Metriken und Parameter, aber keine Artefakte (Diagramme, best.pt).
Dieses Skript schreibt die Pfade auf den lokalen Ordner um.

Ablauf:
  1. Auf Colab: mlflow.db und den Ordner mlartifacts/ herunterladen (z. B. als ZIP).
  2. Beides in den Projekt-Root legen (vorhandene lokale mlflow.db vorher sichern!).
  3. python -m src.mlflow_relocate mlflow.db mlartifacts
  4. mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
from __future__ import annotations

import argparse
import shutil
import sqlite3
from pathlib import Path

MARKER = "/mlartifacts"


def _rewrite(uri: str | None, new_root: str) -> str | None:
    """'file:///content/x/mlartifacts/<run>/artifacts' -> '<new_root>/<run>/artifacts'"""
    if not uri or MARKER not in uri:
        return uri
    return new_root + uri[uri.rindex(MARKER) + len(MARKER):]


def relocate(db: Path, artifacts_dir: Path, backup: bool = True) -> int:
    db, artifacts_dir = Path(db), Path(artifacts_dir).resolve()
    if not db.exists():
        raise FileNotFoundError(db)
    if not artifacts_dir.is_dir():
        raise FileNotFoundError(f"Artefakt-Ordner fehlt: {artifacts_dir}")
    if backup:
        shutil.copy2(db, db.with_suffix(".db.bak"))
    new_root = artifacts_dir.as_uri()
    changed = 0
    with sqlite3.connect(db) as con:
        for table, key, col in (("experiments", "experiment_id", "artifact_location"),
                                ("runs", "run_uuid", "artifact_uri"),
                                ("logged_models", "model_id", "artifact_location")):
            try:
                rows = con.execute(f"SELECT {key}, {col} FROM {table}").fetchall()
            except sqlite3.OperationalError:          # Tabelle gibt es in älteren MLflow-Versionen nicht
                continue
            for k, uri in rows:
                new = _rewrite(uri, new_root)
                if new != uri:
                    con.execute(f"UPDATE {table} SET {col} = ? WHERE {key} = ?", (new, k))
                    changed += 1
    return changed


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("db", type=Path, help="heruntergeladene mlflow.db")
    ap.add_argument("artifacts", type=Path, help="heruntergeladener Ordner mlartifacts/")
    ap.add_argument("--no-backup", action="store_true", help="keine Sicherung mlflow.db.bak anlegen")
    a = ap.parse_args()
    n = relocate(a.db, a.artifacts, backup=not a.no_backup)
    print(f"✓ {n} Artefakt-Pfade auf {a.artifacts.resolve()} umgeschrieben.")
    print("  Jetzt: mlflow ui --backend-store-uri sqlite:///" + a.db.as_posix())
