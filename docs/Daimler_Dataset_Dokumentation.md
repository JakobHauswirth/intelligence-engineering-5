# Dokumentation: Daimler Truck – Object Detection

**Projekt:** Intelligence Engineering – Objekterkennung für Fahrerassistenzsysteme  
**Stand:** 19.12.2026

## 1. Ausgangslage

Ziel ist ein Proof of Concept für ein Objekterkennungssystem auf Basis der Spiegelkameras eines Lkw, das die radarbasierte Umfelderkennung ergänzt und Fehlalarme reduziert. Zu erkennen sind mindestens Pkw, Lkw, Fahrräder und Fußgänger. Gefordert sind Genauigkeit, Reproduzierbarkeit, Auslieferbarkeit und Wartbarkeit. Code wird daher mit Git, Daten und Modelle werden mit DVC versioniert.

## 2. Projektsetup

**Bearbeitung:** 16.11.–24.11.2026

**Vorgehen:** Git-Repository mit README, `.gitignore` und Ordnerstruktur (`src/`, `notebooks/`, `docs/`, `data/`, `models/`, `results/`); virtuelle Python-Umgebung mit `requirements.txt`; Initialisierung von DVC.

**Begründung:** Eine projektspezifische Umgebung mit festgehaltenen Abhängigkeiten stellt identische Paketversionen auf allen Rechnern sicher. Handgeschriebene Dateien werden in Git versioniert, generierte oder große Dateien nicht.

## 3. Datenversionierung und Basismodell

**Bearbeitung:** 23.11.–26.11.2026

**Vorgehen:** Aus den vorgeschlagenen Datensätzen (COCO, KITTI) wurde KITTI gewählt (7.481 Bilder, 5.985 Train / 1.496 Val, 8 Klassen) und mit DVC in einem gemeinsamen Google-Cloud-Bucket versioniert. Inferenz mit dem vorgeschlagenen YOLOv8 in der Variante YOLOv8n (COCO-Gewichte) und Messung von Latenz und Durchsatz bei Batchgrößen 1–16 auf CPU: 45 ms je Bild bei Batch 1, ca. 24 ms je Bild bei größeren Batches, jedoch ca. 190 ms Wartezeit für ein 8er-Paket.

**Begründung:**
- KITTI enthält ausschließlich Straßenszenen mit den geforderten Klassen und liegt im YOLO-Format vor; COCO deckt dagegen überwiegend Alltagsszenen ab.
- Git ist für große Binärdaten ungeeignet; DVC ordnet jedem Code-Stand eindeutig eine Datenversion zu.
- YOLOv8n als kleinste Variante dient zunächst der Validierung der Pipeline.
- Für ADAS ist die Einzelbild-Latenz maßgeblich, da jedes Kamerabild unmittelbar ausgewertet werden muss. Batching erhöht den Durchsatz, verlängert aber die Reaktionszeit.

## 4. Datensatzversionen

**Bearbeitung:** 03.12.2026

**Vorgehen:** KITTI als Version v1. Ein Skript entfernt je Split zufällig 10 % der Bilder samt Labels und ergänzt 5 % horizontal gespiegelte Kopien mit angepassten Labels (Seed 42); das Ergebnis ist Version v2. Anschließend wird v1 über den zugehörigen Git-Stand und `dvc checkout` wiederhergestellt.

| Version | DVC-Hash | Dateien |
|---|---|---|
| v1 | `af35bec1…` | 14.966 |
| v2 | `53d3025a…` | 14.218 |

**Begründung:** Die skriptbasierte Änderung mit festem Seed ist wiederholbar. Gespiegelte Kopien liefern neue Dateien mit gültigen Labels, ohne externe Daten zu benötigen. Ultralytics-Cache-Dateien werden über `.dvcignore` ausgeschlossen, da sie den Datenstand sonst verändern.

## 5. Modellvergleich

**Bearbeitung:** 26.11.–04.12.2026

**Vorgehen:** Fine-Tuning vortrainierter COCO-Modelle auf KITTI v1 mit identischem Split und identischen Einstellungen auf einer GPU (NVIDIA L4). Ein Vorversuch mit RT-DETR-L ergab geringere Genauigkeit bei etwa doppelter Latenz gegenüber YOLOv8l; der Hauptvergleich erfolgt daher zwischen YOLOv8n und YOLOv8l.

| | YOLOv8n | YOLOv8l |
|---|---:|---:|
| Parameter | 3,1 Mio. | 43,6 Mio. |
| mAP50-95 | 0,644 | 0,752 |
| AP50 Fußgänger / Radfahrer | 0,805 / 0,845 | 0,880 / 0,907 |
| Latenz Einzelbild | 9,6 ms | 14,3 ms |
| Durchsatz (Batch 8) | 388 Bilder/s | 186 Bilder/s |

Ergebnisse werden zusammen mit DVC-Hash und Git-Stand gespeichert, trainierte Gewichte mit DVC versioniert.

**Empfehlung:** YOLOv8n für das Steuergerät im Lkw. Es ist auch ohne GPU echtzeitfähig (ca. 22 Bilder/s auf einer Laptop-CPU), benötigt nur ein Neunzehntel der Rechenoperationen von YOLOv8l und ist mit 6,5 MB statt 87,6 MB deutlich kleiner. YOLOv8l eignet sich dort, wo ausreichend Rechenleistung vorhanden ist, etwa für das Vorlabeln neuer Daten.

**Qualitative Beobachtung:** Beide Modelle erkennen einzelne Fußgänger und Pkw zuverlässig. YOLOv8l vergibt höhere Konfidenzen und erkennt teilweise verdeckte Personen in Gruppen, die YOLOv8n übersieht. Der Genauigkeitsvorsprung von YOLOv8l (+7,5 Punkte AP50 bei Fußgängern, +6,2 bei Radfahrern) ist damit der Preis der Entscheidung für YOLOv8n und muss in der Systemauslegung berücksichtigt werden.

**Begründung:** Der Vergleich eines kleinen und eines großen Modells bildet den zentralen Zielkonflikt im Fahrzeug ab: begrenzte Rechenleistung des Steuergeräts gegenüber der Anforderung, Fußgänger und Radfahrer zuverlässig zu erkennen.

## 6. Daimler-Datensatz: manuelle Annotation

**Bearbeitung:** 02.12.2026

**Vorgehen:** Der bereitgestellte Daimler-Truck-Datensatz (299 Bilder, 320 × 320 Pixel) wurde mit dem vorgegebenen Tool Label Studio annotiert. 70 Bilder wurden vollständig manuell gelabelt, mit sieben Klassen: Bus, Car, Cyclist, Motorcycle, Pedestrian, Truck, Van. Regeln: eng anliegende Boxen, bei Verdeckung nur der sichtbare Teil, einheitliche Kriterien für alle Bilder.

**Begründung:**
- Die Klassen decken die geforderten Objekte (Pkw, Lkw, Fahrräder, Fußgänger) ab und ergänzen weitere relevante Verkehrsteilnehmer im Umfeld eines Lkw (Bus, Motorrad).
- *Cyclist* statt *bicycle*, da sicherheitsrelevant die Person auf dem Fahrrad ist.
- *Van* als eigene Klasse, da Transporter im Lieferverkehr häufig sind und sich in Größe und Form deutlich von Pkw unterscheiden.
- Einheitliche Annotationsregeln sind Voraussetzung für konsistente Labels und damit für die Modellqualität.

**Objekte je Klasse** (finaler Datensatz, 299 Bilder):

| Klasse | Boxen | Bilder mit Klasse |
|---|---:|---:|
| Pedestrian | 199 | 189 |
| Car | 155 | 38 |
| Cyclist | 117 | 117 |
| Van | 70 | 70 |
| Truck | 29 | 10 |
| Motorcycle | 14 | 9 |
| Bus | 4 | 3 |
| **Gesamt** | **588** | |

Der Datensatz ist deutlich unausgewogen: Bus und Motorcycle sind kaum vertreten. 187 Bilder enthalten genau ein Objekt; Pkw treten dagegen meist gehäuft auf (Parkplatzszenen). 163 der 588 Boxen umfassen weniger als 0,5 % der Bildfläche, 76 berühren den Bildrand.

**Schwierige Beispiele**

![Schwierige Annotationsbeispiele](img/schwierige_beispiele.png)

- **(a) Ungewöhnliche Perspektive:** Die Spiegelkamera blickt steil von oben auf eine Testpuppe auf einer Trägerplattform; durch die Fischaugen-Optik ist die Figur verzerrt. Annotiert wurde die Figur, nicht die Plattform.
- **(b) Entfernte, verdeckte Fahrzeuge:** Die geparkten Pkw sind nur wenige Pixel groß und verdecken sich gegenseitig; die Abgrenzung von Car und Van ist kaum möglich. Jedes Fahrzeug wurde einzeln, bei Verdeckung nur im sichtbaren Teil annotiert.
- **(c) Überbelichtung und Bildrand:** Geringer Kontrast, ein Motorrad ist am oberen Bildrand nur teilweise sichtbar, ein Fußgänger am rechten Rand angeschnitten. Annotiert wurde jeweils der sichtbare Teil.

**Uneindeutige Entscheidungen**
- **Testpuppen:** Fußgänger- und Radfahrer-Dummies auf Trägerplattformen wurden wie reale Personen annotiert, da sie im Testszenario diese repräsentieren.
- **Car oder Van:** Die häufigste Korrektur der YOLO-Vorschläge (39-mal Car → Van). Die Grenze zwischen Kombi, SUV und Transporter ist aus der Spiegelperspektive oft nicht eindeutig.
- **Pedestrian oder Cyclist:** Zweithäufigste Korrektur (35-mal Pedestrian → Cyclist). Bei Draufsicht ist das Fahrrad unter der Person teilweise nicht zu erkennen.
- **Angeschnittene und sehr kleine Objekte:** Annotiert, solange das Objekt erkennbar ist, da gerade Objekte am Rand des Sichtfelds für Abbiege- und Spurwechselassistenten relevant sind.

**Zu entfernende Bilder**

![Nahezu identische Folgebilder](img/nahezu_duplikate.png)

Die Bilder sind Standbilder aus Videosequenzen. 97 von 281 Video-Standbildern liegen höchstens 5 Sekunden hinter dem vorherigen und sind teils nahezu identisch (Beispiel: 6 Sekunden Abstand, mittlere Pixeldifferenz unter 1 %). Solche Duplikate erhöhen den Annotationsaufwand ohne Informationsgewinn und verfälschen die Evaluation, wenn ein Bild im Training und sein Nachbarbild in der Validierung liegt. Sie wären auszudünnen oder zumindest gemeinsam einem Split zuzuordnen. Bilder mit Überbelichtung oder starker Verzerrung sollten dagegen im Datensatz bleiben, da sie reale Einsatzbedingungen abbilden.

**Aufwand für 10.000 Bilder:** Bei der gemessenen manuellen Annotationszeit (Median 12 s je Bild) ergäben sich rund 33 Stunden reine Annotationszeit, mit Vorannotation durch YOLO rund 24 Stunden (Abschnitt 7). Für Datensätze dieser Größe ist eine rein manuelle Annotation daher nicht wirtschaftlich; sinnvoll sind Vorannotation und die gezielte Prüfung unsicherer Vorhersagen.

## 7. Daimler-Datensatz: Pseudo-Labeling

**Bearbeitung:** 07.12.–11.12.2026

**Vorgehen:**
1. Vorannotation der übrigen Bilder mit YOLOv8l (COCO-Gewichte, Bildgröße 640, Konfidenzschwelle 0,10) und Abbildung der COCO-Klassen auf die Projektklassen.
2. Import in Label Studio und manuelle Prüfung jedes Bildes: Löschen falscher, Korrektur ungenauer und Ergänzen fehlender Boxen.
3. Zusammenführung über den JSON-Export von Label Studio zu einem YOLO-Datensatz `data/daimler/` (Bilder, Labels, Quelldateien, `meta.csv` mit Herkunft je Bild); fehlende Annotationen wurden ergänzt.
4. Versionierung des Datensatzes mit DVC; Prüfung der Vollständigkeit über einen frischen Klon.

**Ergebnis:** 299 Bilder mit 588 Boxen (122 manuell, 177 aus korrigierten Vorschlägen). Von den Vorschlägen wurden 42 % unverändert übernommen, 27 % waren Fehlalarme, am häufigsten übersehen wurden Fußgänger und Radfahrer. Die Annotationszeit je Bild sank um rund 27 % (Median). Details in `notebooks/03_daimler_pseudo_labeling_dvc.ipynb`.

**Begründung:**
- Die Vorannotation außerhalb von Label Studio mit anschließendem Import entspricht der bevorzugten Variante der Aufgabenstellung.
- Ein großes Modell liefert bessere Vorschläge; die Laufzeit ist bei einmaliger Vorannotation nachrangig.
- Die niedrige Schwelle bevorzugt überzählige Boxen, da Löschen schneller ist als Neuzeichnen.
- Ungeprüfte Pseudo-Labels würden Modellfehler ins Training übertragen.
- Nur der JSON-Export enthält die Herkunft jeder Box und die Bearbeitungszeit und ermöglicht so die quantitative Auswertung.
- Bilder und Labels in einem DVC-Ordner gehören stets zur selben Version.

## 8. Experiment-Tracking

**Bearbeitung:** 11.12.2026

**Vorgehen:** Ein gemeinsames Tracking-Modul protokolliert je Trainingslauf in MLflow Parameter, Datensatzversion (DVC-Hash), Metriken (Precision, Recall, mAP50, mAP50-95, Trainingszeit) und Artefakte (Trainingsdiagramme, Confusion Matrix, `best.pt`). Verglichen werden:

| Experiment | Training | Validierung |
|---|---|---|
| A – Baseline | 102 manuell annotierte Bilder | 20 manuell annotierte Bilder |
| B – Auto-Labels | A + 177 korrigierte Pseudo-Labels | dieselben 20 Bilder |

Beide Experimente verwenden YOLOv8n mit COCO-Gewichten, Bildgröße 640 und bis zu 100 Epochen mit Early Stopping. Der KITTI-Modellvergleich aus Abschnitt 5 wird ebenfalls mit MLflow erfasst.

**Begründung:** Identische Einstellungen und ein identisches, ausschließlich manuell annotiertes Validierungsset stellen sicher, dass sich die Experimente nur in den Trainingsdaten unterscheiden. Die Aufteilung wird mit festem Seed aus `meta.csv` erzeugt, sodass der versionierte Datensatz unverändert bleibt.

**Stand:** Tracking-Infrastruktur implementiert, Trainingsläufe ausstehend.

## 9. Experiment D: größerer Datensatz (Task D1)

**Bearbeitung:** 18.12.–19.12.2026

**Vorgehen:**
1. **Sichtung** der bereitgestellten, ungelabelten Datensätze DT V2 (2.964 Bilder) und DT V3 (1.130 Bilder), jeweils 320 × 320 Pixel. V2 enthält jedes der 988 Ausgangsbilder dreifach als augmentierte Kopie und stammt von denselben Aufnahmetagen wie der Datensatz aus Abschnitt 6 (29.08.–27.09.2023). V3 umfasst 49 Aufnahmezeitpunkte eines Fahrzeugs an einem Tag mit je sechs Kameraansichten.
2. **Erzeugung der Annotationen** mit einem Lehrermodell: YOLOv8s (COCO-Gewichte), nachtrainiert auf den geprüften Bildern aus Abschnitt 7, und zwar nur auf denen der Trainingstage (239 Bilder). Bewertet wurde es an den 60 Bildern der Validierungs- und Testtage. Anschließend Vorannotation aller 4.094 Bilder (Konfidenzschwelle 0,25), Ergebnis: 9.145 Boxen.
3. **Prüfung** einer nach Split und Quelle geschichteten Stichprobe von 48 Bildern in Label Studio. Die korrigierten Labels ersetzen die Vorschläge.
4. **Aufteilung:** V2 nach Aufnahmetagen (12.09.2023 → Validierung, 27.09.2023 → Test, übrige Tage → Training). V3 nach Aufnahmezeitpunkten, wobei Zeitpunkte im Abstand von bis zu 60 s eine Gruppe bilden. Alle Kopien und Kameraansichten einer Szene liegen im selben Split.
5. **Versionierung** von `data/daimler_large/` mit DVC, einschließlich `meta.csv` (Quelle, Gruppe, Split, Label-Status je Bild) und Label-Studio-Export. Details in `notebooks/07_d1_daimler_datensatz_v2_v3.ipynb`.

| Split | V2 | V3 | Gesamt | Anteil |
|---|---:|---:|---:|---:|
| Training | 2.064 | 789 | 2.853 | 69,7 % |
| Validierung | 435 | 173 | 608 | 14,9 % |
| Test | 465 | 168 | 633 | 15,5 % |

Validierungs- und Testset sind damit für alle weiteren Experimente festgelegt.

**Ergebnis der Prüfung** (124 Vorschläge, 48 Bilder):

| Status | Boxen | Anteil an Vorschlägen |
|---|---:|---:|
| unverändert übernommen | 79 | 64 % |
| gelöscht (Fehlalarm) | 29 | 23 % |
| Klasse geändert | 14 | 11 % |
| Position angepasst | 2 | 2 % |
| ergänzt (übersehen) | 49 | – |

Rund ein Drittel der tatsächlich vorhandenen Objekte (49 von 144) wurde nicht erkannt, vor allem Pkw (27) und Lkw (14). 9 der 14 Klassenkorrekturen betreffen die Verwechslung von Car und Van, 4 weitere die Korrektur zu Truck. Auf den unbekannten Tagen erreicht das Lehrermodell mAP50-95 = 0,21 (Precision 0,56, Recall 0,43). Das beste Ergebnis lag bereits nach der ersten Epoche vor, danach verschlechterte sich das Modell. Das deutet auf Überanpassung an die wenigen Trainingstage hin. Für die ungeprüften Trainingslabels ist eine vergleichbare Fehlerquote anzunehmen.

**Leakage-Prüfung** (Bild-Hash, Abstand ≤ 20 zum ähnlichsten Trainingsbild): Im Testset ist kein V2-Bild auffällig. Im Validierungsset sind es 98 von 435. Die Sichtprüfung zeigt jeweils dieselbe Stelle des Prüfgeländes mit anderen Objekten, also keine Duplikate, sondern die gemeinsame Umgebung aller Aufnahmen. Validierung und Test messen damit die Erkennung neuer Szenen auf bekanntem Gelände.

![Ähnlichste Paare aus Validierung und Training](../results/d1/leakage_beispiele.png)

**Begründung:**
- Bilder derselben Fahrt sind stark korreliert und dürfen laut Aufgabenstellung nicht auf mehrere Splits verteilt werden. Da die Testfahrten wiederholt dieselbe Strecke befahren, genügt eine Trennung nach Fahrsequenzen nicht: Bei Gruppierung nach 30-s-Abständen hatten 117 von 453 Validierungsbildern ein nahezu identisches Bild im Training. Erst die Trennung nach Aufnahmetagen verhindert das. Die beiden gewählten Tage kommen den geforderten 15 % am nächsten.
- Augmentierte Kopien und gleichzeitige Kameraansichten zeigen dieselbe Szene und werden daher nie getrennt.
- Das Lehrermodell wird auf Projektdaten nachtrainiert, da die COCO-Klassen weder Van noch Cyclist enthalten. Bewertet wird es nur an Tagen außerhalb seines Trainings, um die Qualität der Vorschläge unverzerrt zu schätzen.
- Eine vollständige Prüfung aller 4.094 Bilder hätte bei der gemessenen Zeit von rund 9 s je Bild etwa 10 Stunden gedauert. Die Stichprobe liefert eine Qualitätsschätzung für die übrigen Labels.
- Der Label-Studio-Export liegt im versionierten Datensatz, sodass die Auswertung ohne lokale Pfade reproduzierbar ist.

## 10. Versionierungskonzept

| Art | Ablage |
|---|---|
| Code, Notebooks, Dokumentation, kleine Ergebnisse (`results/`) | Git |
| Datensätze (`data/kitti`, `data/daimler`, `data/daimler_large`), trainierte Modelle (`models/trained`) | DVC |
| Virtuelle Umgebung, Trainingsläufe, vortrainierte Gewichte, MLflow-Datenbank | lokal, über `.gitignore` ausgeschlossen |

Daten werden mit `git pull` und `dvc pull` bereitgestellt. Versioniert wird ausschließlich manuell über das Terminal, nicht aus Notebooks heraus, damit jede neue Daten- oder Modellversion bewusst veröffentlicht wird.
