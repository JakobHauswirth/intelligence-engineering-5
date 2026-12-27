# intelligence-engineering-5

# Objekterkennung für die MirrorCam eines Lkw (ADAS)

## Projektziel

Proof of Concept für ein Objekterkennungssystem auf Basis der Spiegelkameras (MirrorCam) eines Lkw. Das System soll die radarbasierte Umfelderkennung ergänzen und Fehlalarme reduzieren. Erkannt werden mindestens Pkw, Lkw, Radfahrer und Fußgänger. Neben der Genauigkeit stehen Reproduzierbarkeit, Auslieferbarkeit und Wartbarkeit im Vordergrund: Code wird mit Git versioniert, Daten und Modelle mit DVC (Google Cloud Storage), Experimente mit MLflow.

## Team

- Jakob Hauswirth
- Navin Fischer
- Sven Schild

## Ergebnisse (Kurzfassung)

| Schritt | Ergebnis | Details |
|---|---|---|
| Basismodell (KITTI) | YOLOv8n: 45 ms je Bild auf CPU (Batch 1) | `notebooks/YOLOv8_Model_Deployment.ipynb` |
| Modellvergleich (KITTI) | YOLOv8n mAP50-95 0,644 / 9,6 ms, YOLOv8l 0,752 / 14,3 ms (GPU); Empfehlung YOLOv8n für das Steuergerät | `notebooks/02_yolo_vs_rtdetr_advanced.ipynb` |
| Datenversionierung | KITTI v1 → v2 → v1 reproduziert, Trainingsergebnis bitgleich | `notebooks/06_dvc_reproducibility.ipynb` |
| Daimler-Datensatz | 299 Bilder, 588 Boxen, 7 Klassen; Pseudo-Labeling spart ca. 27 % Zeit je Bild | `notebooks/03_daimler_pseudo_labeling_dvc.ipynb` |
| Experimente A/B/C (MLflow) | B (manuelle + korrigierte Auto-Labels) am besten, Val-Werte wegen Data Leakage zu optimistisch | `notebooks/04_mlflow_experiment_tracking.ipynb` |
| Experiment D1 | 4.094 Bilder (V2 + V3), 443 davon von Hand geprüft; Aufteilung nach Fahrten 2.817 / 722 / 555 | `notebooks/07_d1_daimler_datensatz_v2_v3.ipynb`, `notebooks/07b_d1_neue_aufteilung.ipynb` |
| Experiment D2 | Bagging-Ensemble (NMS/WBF) | `notebooks/08_d2_bagging_ensemble.ipynb` |

Vorgehen, Begründungen und Zahlen im Detail: `docs/Daimler_Dataset_Dokumentation.md`.

## 1. Voraussetzungen

Folgende Software muss installiert sein:

- Python
- pip
- Git
- Google Cloud CLI

Die Google Cloud CLI kann unter folgendem Link heruntergeladen werden:

https://cloud.google.com/sdk/docs/install

## 2. Repository klonen

```bash
git clone <repository-url>
cd <repository-name>
```

## 3. Virtuelle Python-Umgebung einrichten

Eine virtuelle Umgebung verhindert Konflikte mit anderen lokal installierten Python-Bibliotheken.

```bash
python -m venv .venv
```

### macOS / Linux

```bash
source .venv/bin/activate
```

### Windows (PowerShell)

```powershell
.venv\Scripts\Activate.ps1
```

## 4. Abhängigkeiten installieren

Alle benötigten Python-Bibliotheken werden über die `requirements.txt` installiert.

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Die Installation kann aufgrund der umfangreichen Machine-Learning-Abhängigkeiten einige Minuten dauern.

Optional können die installierten Abhängigkeiten auf Konflikte überprüft werden:

```bash
pip check
```

## 5. Google Cloud authentifizieren

Der Datensatz befindet sich in einem privaten Google Cloud Storage Bucket.

Vor dem erstmaligen Download muss eine Authentifizierung mit dem freigeschalteten Google-Account erfolgen:

```bash
gcloud auth application-default login
```

Im Browser muss der Google-Account ausgewählt werden, für den die Zugriffsberechtigung erteilt wurde.

Es ist nicht notwendig, ein eigenes Google-Cloud-Projekt oder einen eigenen Bucket zu erstellen.

## 6. Datensatz herunterladen

Der Datensatz wird nicht direkt im Git-Repository gespeichert, sondern über DVC verwaltet.

```bash
dvc pull
```

DVC lädt automatisch die zum aktuellen Git-Stand passende Datenversion herunter und stellt die ursprüngliche Ordnerstruktur wieder her.

## 7. Jupyter Notebook starten

```bash
jupyter notebook
```

Anschließend können die Notebooks im Browser geöffnet und ausgeführt werden.

### Experiment Tracking mit MLflow

Trainings werden über `src/mlflow_tracking.py` mit MLflow protokolliert (Metriken je Epoche und final, Trainingsinfos, Datensatzversion aus DVC, Artefakte wie Confusion Matrix und `best.pt`). Das Modul funktioniert mit jeder Ultralytics-Datensatz-YAML und mit YOLO- und RT-DETR-Modellen:

| Notebook | MLflow-Experiment | Inhalt |
|---|---|---|
| `04_mlflow_experiment_tracking.ipynb` | `daimler-pseudo-labeling` | Exp 1 vortrainiertes Modell ohne Fine-Tuning (P), Exp 2 nur manuelle Labels (A), Exp 3 zusätzlich korrigierte Auto-Labels (B), Exp 4 stärkere Augmentation (C), Exp 5 Rebalancing (R); je 2 Seeds; Data-Leakage-Prüfung; Produktionskandidat |
| `05_kitti_mlflow_tracking.ipynb` | `kitti-model-comparison` | YOLOv8n vs. YOLOv8l (optional RT-DETR-L) auf KITTI |
| `06_dvc_reproducibility.ipynb` | `kitti-dvc-reproducibility` | Reproduzierbarkeit: KITTI v1 → v2 → v1 per Git/DVC wechseln und je ein Training; Run 3 muss Run 1 exakt wiederholen |
| `08_d2_bagging_ensemble.ipynb` | `daimler-bagging-ensemble` | Experiment D2 auf `data/daimler_large` (Aufteilung aus Notebook 07): Baseline auf allen Trainingsbildern, 3 Bagging-Modelle auf Bootstrap-Stichproben, Ensemble per NMS und WBF (`src/ensemble.py`); Genauigkeit auf Val und Test, Latenz je Bild |
| `09_gepruefte_labels_neu_trainieren.ipynb` | `daimler-clean-labels` | Neu trainieren mit geprüften Labels: Varianten N (Lehrer-Labels), A (nur geprüfte), B (N → geprüfte), T (Lehrer YOLOv8m), C (Pseudo-Labels vom neuen Lehrer), A4 (4 Klassen); Bewertung auf dem geprüften Testset in 7 und 4 Klassen mit Bootstrap-Konfidenzintervallen |

Fertige Runs mit gleicher Konfiguration werden übersprungen, abgebrochene Trainings beim nächsten Ausführen fortgesetzt. Die Runs werden lokal in `mlflow.db` und `mlartifacts/` im Projekt-Root gespeichert.

#### Ergebnisse ansehen

Die MLflow-Oberfläche in einem zweiten Terminal im Projekt-Root starten:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Danach http://127.0.0.1:5000 öffnen, das Experiment auswählen und die Runs über **Compare** vergleichen. Die Vergleichstabelle und die Diagramme stehen außerdem am Ende des Notebooks und in `results/mlflow/`, `results/mlflow_kitti/`, `results/d2/` bzw. `results/clean_labels/`.

Das von Notebook 04 – bzw. mit geprüften Labels von Notebook 09 – ausgewählte beste Modell steht unter **Models** als `daimler-detector` mit dem Alias `production` und lässt sich in Python laden mit `mlflow.artifacts.download_artifacts("models:/daimler-detector@production")`.

#### Neues Experiment ergänzen

Alle Experimente eines Notebooks werden mit denselben `TRAIN_ARGS` trainiert; ein Experiment gibt nur an, was sich unterscheidet. Den Eintrag im Notebook im Abschnitt 2 (Konfiguration) ergänzen und das Notebook erneut ausführen – bereits fertige Experimente werden dabei nicht neu trainiert.

**KITTI (Notebook 05)** – ein weiterer Eintrag in der Liste `EXPERIMENTS`:

```python
Experiment(
    key="YOLOv8s-1024",            # eindeutiger Kurzname, Spalte in der Vergleichstabelle
    name="YOLOv8s_imgsz1024",      # Name des MLflow-Runs
    data=DATA_YAML,                # Ultralytics-Datensatz-YAML
    weights="yolov8s.pt",          # Startgewichte; für RT-DETR: weights="rtdetr-l.pt", model_type="rtdetr"
    dvc_files=[DVC_FILE],          # .dvc-Datei der Daten, für die Datensatzversion
    train_args=dict(imgsz=1024),   # nur Abweichungen von TRAIN_ARGS
    description="YOLOv8s mit größerer Bildgröße",
),
```

**Daimler (Notebook 04)** – ein weiterer Eintrag in der Liste `EXPERIMENT_DEFS`. `train_herkunft` legt fest, welche Bilder (Spalte `herkunft` in `data/daimler/meta.csv`) ins Training kommen; das Val-Set bleibt für alle Experimente gleich:

```python
dict(key="D", name="D_mixup", train_herkunft=("manual", "auto_corrected"),
     description="Wie B, zusätzlich mit Mixup",
     train_args=dict(mixup=0.2)),
```

Welche Experimente in der Vergleichstabelle gegeneinander gerechnet werden (Δ-Spalten), legt in Notebook 04 die Liste `PAIRS` in Abschnitt 6 fest, z. B. `("D", "B")` für das neue Experiment gegenüber B. In Notebook 05 wird jedes Experiment mit dem ersten verglichen.

#### Training auf Google Colab

1. Notebook in Colab öffnen (*Datei → Notebook öffnen → GitHub* → `JakobHauswirth/intelligence-engineering-5`) und unter *Laufzeit → Laufzeittyp ändern* eine GPU auswählen.
2. Alle Zellen ausführen. Die Zelle **„0. Google Colab“** ganz oben klont das Repository, installiert die Pakete und fragt nach dem Google-Account mit Zugriff auf den Bucket – dort nichts eintragen oder einfügen. Bietet Colab nach der Installation einen Neustart der Sitzung an: neu starten und die Zellen erneut ausführen.
3. Am Ende des Notebooks lädt die Zelle unter „Ergebnisse sichern“ automatisch eine Datei `mlflow_export_<experiment>_<datum>_<uhrzeit>.zip` herunter (MLflow-Datenbank, Artefakte, Ergebnisse). Der Browser-Tab mit Colab muss dafür offen sein; manche Browser fragen beim ersten Mal, ob Colab Dateien herunterladen darf. Kommt nichts an: links im Colab-Dateibrowser unter `/content` Rechtsklick auf die Datei → *Herunterladen*. **Erst danach die Sitzung beenden** – Colab löscht dabei alle Dateien.
4. Lokal jeden Export in einen **eigenen Ordner** entpacken – nicht in den Projekt-Root, sonst ersetzt die neue `mlflow.db` die vorhandene. MLflow speichert die Artefakt-Pfade des Colab-Rechners; deshalb die Pfade einmal auf den eigenen Rechner umschreiben und dann die Oberfläche starten. Im Projekt-Root in PowerShell (nimmt automatisch den neuesten Export aus dem Downloads-Ordner):

   ```powershell
   $zip = Get-ChildItem $HOME\Downloads\mlflow_export_*.zip | Sort-Object LastWriteTime | Select-Object -Last 1
   $dir = "mlflow_exports\$($zip.BaseName)"
   Expand-Archive $zip.FullName -DestinationPath $dir
   python -m src.mlflow_relocate "$dir\mlflow.db" "$dir\mlartifacts"
   mlflow ui --backend-store-uri "sqlite:///$($dir -replace '\\', '/')/mlflow.db"
   ```

   Der Ordner `mlflow_exports/` wird von Git ignoriert. Die Ergebnisse im Unterordner `results/` des Exports nur dann nach `results/` im Repository kopieren und committen, wenn sie aus dem echten Training stammen (nicht aus einem Probelauf mit `QUICK_RUN = True`).

5. Das Notebook in Colab nicht nach GitHub zurückspeichern.

## 8. Änderungen beziehen

Um den aktuellen Stand des Projekts einschließlich der zugehörigen Datenversion herunterzuladen:

```bash
git pull
dvc pull
```

Falls sich die Python-Abhängigkeiten geändert haben:

```bash
pip install -r requirements.txt
```

## 9. Datensatz aktualisieren

Falls Änderungen am Datensatz vorgenommen werden, müssen diese zunächst mit DVC erfasst werden:

```bash
dvc add data/raw/
dvc push
```

Anschließend werden die aktualisierten DVC-Metadaten mit Git versioniert:

```bash
git add data/raw.dvc data/.gitignore
git commit -m "Update dataset"
git push
```

Änderungen am Originaldatensatz sollten vorher innerhalb der Gruppe abgestimmt werden.

## 10. Versionierung

| Bestandteil | Versionierung |
|---|---|
| Python-Code | Git |
| Jupyter Notebooks | Git |
| Requirements | Git |
| DVC-Konfiguration | Git |
| `.dvc`-Metadatendateien | Git |
| Bilddatensatz | DVC |
| Große trainierte Modelle | DVC, sofern eingerichtet |
| MLflow-Runs (`mlflow.db`, `mlartifacts/`) | Keine (lokal); Vergleichstabellen und Diagramme in `results/mlflow*/` über Git |
| Trainingsläufe (`runs/`) | Keine |
| Virtuelle Umgebung | Keine |
| Zugangsdaten und API-Keys | Keine |

Zugangsdaten, API-Keys und private Konfigurationsdateien dürfen nicht in das Git-Repository eingecheckt werden.

## 11. Wichtige Befehle

| Befehl | Beschreibung |
|---|---|
| `git pull` | Aktuellen Quellcode herunterladen |
| `git push` | Git-Commits hochladen |
| `dvc pull` | Daten herunterladen |
| `dvc push` | Daten hochladen |
| `dvc status` | Änderungen an versionierten Daten überprüfen |
| `dvc add` | Dateien oder Verzeichnisse versionieren |
| `pip install -r requirements.txt` | Abhängigkeiten installieren |
| `jupyter notebook` | Jupyter starten |
| `mlflow ui --backend-store-uri sqlite:///mlflow.db` | MLflow-Oberfläche starten |

## 12. Troubleshooting

### Zugriff auf den Datensatz verweigert (403)

Überprüfen, ob der richtige Google-Account verwendet wird und die erforderlichen Bucket-Berechtigungen vorhanden sind.

Gegebenenfalls erneut authentifizieren:

```bash
gcloud auth application-default login
```

### DVC unterstützt Google Cloud Storage nicht

```bash
pip install "dvc[gs]"
```

### Fehlende Python-Bibliotheken

Überprüfen, ob die virtuelle Umgebung aktiviert wurde, und die Abhängigkeiten erneut installieren:

```bash
pip install -r requirements.txt
```

### Fehlende Daten

```bash
dvc pull
```
