# Dokumentation: Daimler Truck – Object Detection

**Projekt:** Intelligence Engineering – Objekterkennung für Fahrerassistenzsysteme  
**Stand:** 29.12.2026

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

**Vorgehen:** Fine-Tuning vortrainierter COCO-Modelle auf KITTI v1 mit identischem Split und identischen Einstellungen auf einer GPU (NVIDIA L4). RT-DETR-L wurde nur in einem Probelauf (3 Epochen, 10 % der Trainingsbilder) betrachtet. Die Genauigkeit daraus ist nicht aussagekräftig. Die Latenz hängt dagegen kaum vom Training ab und lag etwa doppelt so hoch wie bei YOLOv8l. Der Hauptvergleich erfolgt daher zwischen YOLOv8n und YOLOv8l.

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

**Bearbeitung:** 11.12.–16.12.2026

**Vorgehen:** Ein gemeinsames Tracking-Modul protokolliert je Trainingslauf in MLflow Parameter, Datensatzversion (DVC-Hash), Metriken und Artefakte (Trainingsdiagramme, Confusion Matrix, `best.pt`). Alle Experimente verwenden YOLOv8n mit COCO-Gewichten, dieselben Einstellungen (höchstens 50 Epochen) und dieselben 20 manuell annotierten Validierungsbilder. Angegeben ist der Mittelwert über zwei Seeds. P wird mit auf COCO abgebildeten Klassen bewertet und dient nur als Referenz.

| Experiment | Trainingsbilder | Precision | Recall | mAP50 | mAP50-95 | Zeit (min) |
|---|---:|---:|---:|---:|---:|---:|
| P – vortrainiert, ohne Nachtraining | – | 0,546 | 0,341 | 0,367 | 0,224 | – |
| A – manuelle Labels | 102 | 0,956 | 0,684 | 0,744 | 0,507 | 1,6 |
| B – A + korrigierte Pseudo-Labels | 279 | 0,945 | 0,764 | 0,802 | **0,592** | 4,3 |
| C – B + stärkere Augmentation | 279 | 0,948 | 0,776 | 0,791 | 0,536 | 4,5 |
| R – B + Wiederholung seltener Klassen | 279 | 0,969 | 0,762 | 0,777 | 0,584 | 4,7 |

**Ergebnis:**
- **Pseudo-Labels verbessern das Modell** (B gegenüber A: +0,084 mAP50-95). Der Gewinn entsteht vor allem durch den höheren Recall (+0,080) und liegt über der Streuung zwischen den Seeds (höchstens ±0,034).
- **Stärkere Augmentation und Rebalancing bringen keinen Gewinn** (−0,056 bzw. −0,008 mAP50-95 gegenüber B).
- **Produktionskandidat** ist Experiment B, registriert in der MLflow-Modellverwaltung.
- **Data Leakage liegt vor:** 17 der 20 Validierungsbilder haben ein nahezu identisches Bild im Training. Auf diesen Bildern liegen 24 der 27 Boxen von Pedestrian, Cyclist und Van, die alle einen mAP50 von etwa 1,00 erreichen. Truck kommt nur auf unverdächtigen Bildern vor und erreicht 0,21. Die absoluten Werte sind daher zu optimistisch. In Abschnitt 9 wird deshalb nach Fahrten statt zufällig aufgeteilt.
- **Eingeschränkte Validierung:** Die 20 Bilder enthalten 43 Boxen der Klassen Truck, Pedestrian, Cyclist und Van. Car, Bus und Motorcycle fehlen, der mAP ist also ein Mittel über vier der sieben Klassen.

**Begründung:** Identische Einstellungen und ein identisches Validierungsset stellen sicher, dass sich die Experimente nur in der untersuchten Größe unterscheiden. Die Aufteilung wird mit festem Seed aus `meta.csv` erzeugt, sodass der versionierte Datensatz unverändert bleibt. Details in `notebooks/04_mlflow_experiment_tracking.ipynb`.

## 9. Experiment D: größerer Datensatz (Task D1)

**Bearbeitung:** 18.12.–19.12.2026 (erste Fassung), 22.12.–26.12.2026 (weitere Prüfung, neue Aufteilung)

**Vorgehen:**
1. **Sichtung** der bereitgestellten, ungelabelten Datensätze DT V2 (2.964 Bilder) und DT V3 (1.130 Bilder), jeweils 320 × 320 Pixel. V2 enthält jedes der 988 Ausgangsbilder dreifach als augmentierte Kopie. V3 umfasst 49 Aufnahmezeitpunkte eines Fahrzeugs an einem Tag mit je sechs Kameraansichten.
2. **Vorannotation** aller 4.094 Bilder mit einem Lehrermodell: YOLOv8s (COCO-Gewichte), nachtrainiert auf 239 geprüften Bildern aus Abschnitt 7 (Konfidenzschwelle 0,25). Auf 60 nicht zum Training verwendeten Bildern erreicht es mAP50-95 = 0,21.
3. **Manuelle Prüfung** von 443 Bildern in Label Studio in drei Runden: 48 Bilder als geschichtete Stichprobe, 300 Bilder mit Schwerpunkt auf seltenen Klassen im Training und 95 Straßenszenen. Bei einer anschließenden Durchsicht wurden 28 Bilder mit uneinheitlichen oder fehlenden Boxen korrigiert.
4. **Übertragung** der geprüften Labels auf 653 augmentierte Kopien derselben Bilder. Die Verzerrung zwischen zwei Kopien wird über gemeinsame Bildmerkmale (SIFT) als affine Abbildung geschätzt und auf die Boxen angewendet.
5. **Aufteilung nach Fahrten** und Versionierung von `data/daimler_large/` mit DVC. `meta.csv` enthält je Bild Quelle, Fahrt, Split und Label-Status (*geprüft*, *übertragen*, *Vorschlag*).

Details in `notebooks/07_d1_daimler_datensatz_v2_v3.ipynb` (Aufbau) und `notebooks/07b_d1_neue_aufteilung.ipynb` (Prüfung und neue Aufteilung).

**Qualität der Vorschläge** (300 Bilder der zweiten Runde, 833 Vorschläge, Stand vor der abschließenden Durchsicht):

| Status | Boxen | Anteil an Vorschlägen |
|---|---:|---:|
| übernommen oder nur in der Position angepasst | 409 | 49 % |
| gelöscht (Fehlalarm) | 334 | 40 % |
| Klasse geändert | 90 | 11 % |
| ergänzt (übersehen) | 233 | – |

Das Lehrermodell übersah 32 % der Objekte (233 von 732). Ungeprüfte Vorschläge sind damit weder als Trainings- noch als Testgrundlage zuverlässig.

**Korrektur der Aufteilung:** Die erste Fassung trennte V2 nach dem Datum im Dateinamen. Die Sichtung der Bilder zeigte, dass dieses Datum den Zeitpunkt angibt, zu dem das Standbild gespeichert wurde, nicht den Tag der Fahrt. Dadurch lagen fast alle realen Straßenszenen aus V2 im Test, während das V2-Training überwiegend Prüfgelände zeigte. Unter den geprüften Bildern enthielt das Training ein einziges Motorrad. V2 wurde deshalb in 13 Gruppen gegliedert: Straßenfahrten nach Ort, Wetter und Lichtverhältnissen, Aufnahmen vom Prüfgelände als zusammenhängende Blöcke. Jede Gruppe liegt vollständig in einem Split. V3 bleibt nach Aufnahmezeitpunkten gruppiert (Abstand bis 60 s).

![Fahrten in V2 mit Zuordnung zu Training, Validierung und Test](../results/d1_neuaufteilung/fahrten.jpg)

| Split | V2 | V3 | Gesamt | Anteil | davon geprüft | davon übertragen |
|---|---:|---:|---:|---:|---:|---:|
| Training | 2.028 | 789 | 2.817 | 68,8 % | 319 | 462 |
| Validierung | 549 | 173 | 722 | 17,6 % | 27 | 39 |
| Test | 387 | 168 | 555 | 13,6 % | 97 | 152 |

**Geprüfte Objekte je Klasse** (ohne Kopien):

| Klasse | Training vorher | Training neu | Validierung neu | Test neu |
|---|---:|---:|---:|---:|
| Car | 313 | 423 | 81 | 119 |
| Truck | 40 | 92 | 28 | 13 |
| Van | 72 | 84 | 9 | 49 |
| Cyclist | 87 | 80 | 1 | 17 |
| Pedestrian | 94 | 72 | 3 | 63 |
| Motorcycle | 1 | 46 | 2 | 30 |
| Bus | 0 | 3 | 0 | 3 |

**Leakage-Prüfung** (Bild-Hash, Abstand ≤ 20 zum ähnlichsten Trainingsbild): Die einzeln abgegrenzten Straßenfahrten in Validierung und Test sind unauffällig (kleinster Abstand 35). Auffällig sind 98 von 1.277 Bildern, davon 93 vom Prüfgelände in der Validierung. Sie zeigen dieselbe Stelle mit anderen Objekten. Ergebnisse auf dem Prüfgelände fallen daher tendenziell zu gut aus.

**Ergänzende Annotationsregeln:** *Van* umfasst Transporter und Kastenwagen, im Zweifel gilt *Car*. Anhänger gehören zum ziehenden Lkw (*Truck*), alleinstehende Kastenanhänger werden als *Van* annotiert. Spiegelungen und das eigene Fahrzeug werden nicht annotiert.

**Begründung:**
- Bilder derselben Fahrt sind stark korreliert und dürfen laut Aufgabenstellung nicht auf mehrere Splits verteilt werden. Huyen beschreibt diesen Fall als *Group Leakage* und nennt das Verständnis der Datenentstehung als Voraussetzung, um ihn zu vermeiden [1]. Im Zweifel wurden Abschnitte daher zusammengefasst statt getrennt.
- Augmentierte Kopien und gleichzeitige Kameraansichten zeigen dieselbe Szene und werden nie getrennt. Die fertige Aufteilung wurde zusätzlich auf nahezu identische Bilder geprüft, wie in [1] empfohlen.
- Die Übertragung auf Kopien liefert zusätzliche Trainingsbilder mit verlässlichen Labels, ohne den Annotationsaufwand zu erhöhen. Für die Bewertung zählen nur direkt geprüfte Bilder, da Kopien keine unabhängigen Testbilder sind.
- Der Label-Status je Bild macht die Herkunft der Labels nachvollziehbar (*Data Lineage*) und erlaubt es, geprüfte und ungeprüfte Labels im Training getrennt zu behandeln [1].

**Grenzen:** Die Fahrten wurden visuell abgegrenzt, eine Zuordnung zu den Ausgangsvideos liegt nicht vor. Im Validierungsset sind erst 27 Bilder geprüft, Bus fehlt dort ganz. Aussagen zu einzelnen seltenen Klassen sind deshalb nicht belastbar. Ergebnisse, die auf der ersten Aufteilung beruhen, sind mit späteren nicht direkt vergleichbar. Ab dieser Fassung bleiben Validierungs- und Testset für alle weiteren Experimente unverändert.

[1] C. Huyen: *Designing Machine Learning Systems*. O'Reilly, 2022. Abschnitte „Data Leakage“ und „Data Lineage“.

## 10. Versionierungskonzept

| Art | Ablage |
|---|---|
| Code, Notebooks, Dokumentation, kleine Ergebnisse (`results/`) | Git |
| Datensätze (`data/kitti`, `data/daimler`, `data/daimler_large`), trainierte Modelle (`models/trained`) | DVC |
| Virtuelle Umgebung, Trainingsläufe, vortrainierte Gewichte, MLflow-Datenbank | lokal, über `.gitignore` ausgeschlossen |

Daten werden mit `git pull` und `dvc pull` bereitgestellt. Versioniert wird ausschließlich manuell über das Terminal, nicht aus Notebooks heraus, damit jede neue Daten- oder Modellversion bewusst veröffentlicht wird.
