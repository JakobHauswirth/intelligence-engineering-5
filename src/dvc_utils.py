"""Hilfsfunktionen, um DVC-versionierte Daten in Notebooks bereitzustellen."""
from __future__ import annotations

from pathlib import Path


def find_project_root(start: Path | None = None) -> Path:
    """Sucht vom aktuellen Ordner aufwärts nach dem Ordner, der .dvc/ enthält."""
    start = (start or Path.cwd()).resolve()
    for folder in [start, *start.parents]:
        if (folder / ".dvc").is_dir():
            return folder
    raise FileNotFoundError(
        f"Kein DVC-Projekt gefunden (gestartet in {start}). "
        "Notebook bitte innerhalb des geklonten Repositorys starten."
    )


def sync_dvc_data(project_root: Path, dvc_file: Path) -> None:
    """Stellt sicher, dass die Daten zu einer .dvc-Datei zum aktuellen Git-Stand passen.

    - fehlen Daten lokal -> werden aus dem Remote geladen (wie `dvc pull`)
    - lokal geänderte Daten werden NICHT überschrieben, sondern nur gemeldet
    """
    try:
        from dvc.repo import Repo
    except ImportError as e:
        raise ImportError('DVC fehlt in dieser Umgebung: pip install "dvc[gs]"') from e

    rel = dvc_file.resolve().relative_to(project_root.resolve()).as_posix()
    out = rel.removesuffix(".dvc")
    # absolute Pfade: DVC löst relative Ziele sonst gegen das Arbeitsverzeichnis des Notebooks auf
    target_abs = str(dvc_file.resolve())
    with Repo(str(project_root)) as repo:
        status = repo.status(targets=[target_abs])
        if not status:
            print(f"✓ Daten sind aktuell (passt zu {rel}).")
            return

        changes = {
            Path(path).name: state
            for entries in status.values()
            for entry in entries
            if isinstance(entry, dict)
            for path, state in entry.get("changed outs", {}).items()
        }
        if any(state == "modified" for state in changes.values()):
            print(
                f"⚠ Lokale Daten weichen vom versionierten Stand ab: {changes}\n"
                "  Es wird nichts überschrieben. Entweder Änderungen versionieren\n"
                f"  (dvc add {out} && dvc push && git add {rel}) oder\n"
                f"  verwerfen (dvc checkout --force {rel}).\n"
                "  Achtung: Die Datensatzversion in MLflow passt dann nicht zu den Daten!"
            )
            return

        print(f"↓ Hole Daten über DVC (lokaler Cache bzw. GCS-Bucket): {changes or status} ...")
        try:
            repo.pull(targets=[target_abs])
        except Exception as e:
            raise RuntimeError(
                "Download aus dem GCS-Bucket fehlgeschlagen. Prüfen:\n"
                '  1. pip install "dvc[gs]"\n'
                "  2. gcloud auth application-default login (freigeschalteter Account)\n"
                f"Ursprünglicher Fehler: {type(e).__name__}: {e}"
            ) from e
        print("✓ Daten bereitgestellt.")
