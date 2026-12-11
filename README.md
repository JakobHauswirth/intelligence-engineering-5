# intelligence-engineering-5

# Image Classification

Dieses Projekt beschäftigt sich mit der Klassifikation von Bildern mithilfe von Machine Learning. Zur gemeinsamen Entwicklung verwenden wir Git, Python, Jupyter Notebook und Data Version Control (DVC).

Die Trainingsdaten werden zentral in Google Cloud Storage gespeichert und über DVC versioniert.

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
| `04_mlflow_experiment_tracking.ipynb` | `daimler-pseudo-labeling` | Experiment A (nur manuelle Labels) vs. B (zusätzlich korrigierte Auto-Labels) |
| `05_kitti_mlflow_tracking.ipynb` | `kitti-model-comparison` | YOLOv8n vs. YOLOv8l (optional RT-DETR-L) auf KITTI |

Fertige Runs mit gleicher Konfiguration werden übersprungen, abgebrochene Trainings beim nächsten Ausführen fortgesetzt. Die Runs werden lokal in `mlflow.db` und `mlartifacts/` im Projekt-Root gespeichert.

#### Ergebnisse ansehen

Die MLflow-Oberfläche in einem zweiten Terminal im Projekt-Root starten:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Danach http://127.0.0.1:5000 öffnen, das Experiment auswählen und die Runs über **Compare** vergleichen. Die Vergleichstabelle und die Diagramme stehen außerdem am Ende des Notebooks und in `results/mlflow/` bzw. `results/mlflow_kitti/`.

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
dict(key="C", name="C_augmented", train_herkunft=("manual", "auto_corrected"),
     description="Wie B, mit stärkerer Augmentation",
     train_args=dict(degrees=5.0, mixup=0.1, scale=0.7)),
```

Im Vergleich werden alle Experimente gegenüber dem ersten (bzw. dem in `tracker.compare(plan, baseline=...)` angegebenen) Experiment verglichen.

#### Training auf Google Colab

1. Unter *Laufzeit → Laufzeittyp ändern* eine GPU auswählen.
2. Ganz oben im Notebook eine Zelle einfügen und ausführen:

   ```python
   # Für Google Colab
   !git clone https://github.com/JakobHauswirth/intelligence-engineering-5.git
   %cd intelligence-engineering-5/
   !pip install -q "ultralytics==8.4.226" "mlflow==3.18.1" "dvc-gs==3.1.0"

   from google.colab import auth
   auth.authenticate_user()   # Google-Account mit Zugriff auf den Bucket wählen (statt gcloud auth ...)
   ```

   Ohne `%cd intelligence-engineering-5/` bricht die erste Notebook-Zelle mit „Kein DVC-Projekt gefunden“ ab.
3. Notebook wie gewohnt ausführen.
4. **Vor dem Ende der Colab-Sitzung** die MLflow-Daten herunterladen – danach löscht Colab alle Dateien der Sitzung:

   ```python
   !zip -rq mlflow_export.zip mlflow.db mlartifacts results
   from google.colab import files
   files.download("mlflow_export.zip")
   ```

5. Lokal die ZIP-Datei im Projekt-Root entpacken (eine vorhandene lokale `mlflow.db` vorher umbenennen, sie wird sonst überschrieben). MLflow speichert die Artefakt-Pfade des Colab-Rechners; deshalb die Pfade einmal auf den eigenen Rechner umschreiben und dann die Oberfläche wie oben starten:

   ```bash
   python -m src.mlflow_relocate mlflow.db mlartifacts
   mlflow ui --backend-store-uri sqlite:///mlflow.db
   ```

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
