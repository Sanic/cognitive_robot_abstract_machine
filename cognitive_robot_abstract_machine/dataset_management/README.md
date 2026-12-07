# Dataset Manager

Der Dataset Manager verwaltet reale und synthetische Perception-Datensätze. Eine Registry-Version enthält eine logische ID, Metadaten und eine SHA-256-Inventarliste. Erst nach geprüfter Übertragung wird der Eintrag sichtbar. Trainer erhalten lokale Dateien und einen Lockfile mit den verwendeten Versionen, Bildern, Klassen und Splits.

## Speicher konfigurieren

Die Datei kann außerhalb des Repositories liegen. Zugangsdaten kommen aus der Laufzeitumgebung.

~~~yaml
storage_sources:
  institute:
    protocol: ftp
    host: ${INSTITUTE_FTP_HOST}
    username: ${INSTITUTE_FTP_USER}
    password: ${INSTITUTE_FTP_PASSWORD}
    root: /training_data
  local:
    protocol: file
    root: ./warehouse
catalogue: institute
cache: ./cache
journal: ./annotations.sqlite3
taxonomy:
  - name: drinking_container
    sdt_class: DrinkingContainer
  - name: mug
    parent: drinking_container
    sdt_class: Mug
    aliases: [coffee_mug, coffee_cup]
  - name: cup
    parent: drinking_container
    sdt_class: Cup
~~~

Für eine lokale Installation kann der Katalog auf **local** zeigen. Das Protokoll **ftps** aktiviert FTP mit TLS. SFTP und S3/MinIO nutzen die jeweiligen fsspec-Backends und deren optionale Pakete. HTTP eignet sich für lesbare Objekte. Für den Versionskatalog muss das Backend atomare Verzeichniserstellung und Umbenennung ermöglichen. FTP, FTPS, SFTP und das lokale Dateisystem sind hierfür vorgesehen. Bei einem abgebrochenen Prozess kann ein verwaistes Lock-Verzeichnis zurückbleiben. Es darf nach Prüfung entfernt werden, wenn kein Upload mehr läuft.

## Datensatz veröffentlichen

In **Perception Lab → Datensätze → Datensatz anlegen** lässt sich ein vorhandener Ordner als unveränderliche Version registrieren. Die Quelle kann ein Ordner im lokalen Projekt-Workspace oder ein konfigurierter Speicher sein. Der Ordnerpfad ist relativ zur ausgewählten Quelle. Bilder ohne Labels werden unter `images/` erwartet. Vorhandene YOLO- und COCO-Annotationen behalten ihr Quellformat. Die **Dataset-Registry** zeigt alle publizierten Versionen.

Über **Objekte ansehen** sind für jede Klasse bis zu acht Ausschnitte aus verschiedenen annotierten RGB-Aufnahmen erreichbar. Jeder Ausschnitt verlinkt auf das Originalbild. Die Ansicht ist auch für veröffentlichte Experimentgalerien und Collections verfügbar.

Beispiel für die Datei metadata.yaml eines vorhandenen YOLO-Datensatzes.

~~~yaml
origin: real
tasks: [object_detection]
formats: [yolo]
contexts: [tabletop, kitchen]
classes: [mug]
annotation_status: human_verified
~~~

Die Eingabe kann dataset.yaml oder data.yaml verwenden. Bildpfade und YOLO-Bildlisten werden unterstützt. Instanzmasken aus YOLO-Polygonen oder COCO bleiben in der COCO-Ansicht verfügbar. Alle publizierten Bildreferenzen müssen innerhalb des Versionspakets liegen. **import-remote** erstellt einen Snapshot einer vorhandenen FTP-Struktur. **publish** übernimmt ein lokales Paket. Beide lassen die ursprüngliche Quelle bestehen.

~~~sh
~/venvs/cram-env/bin/python -m cognitive_robot_abstract_machine.dataset_management --config storage.yaml \
  publish kitchen-real 1.0.0 ./dataset --metadata metadata.yaml --source institute

~/venvs/cram-env/bin/python -m cognitive_robot_abstract_machine.dataset_management --config storage.yaml \
  list --context kitchen --category mug

~/venvs/cram-env/bin/python -m cognitive_robot_abstract_machine.dataset_management --config storage.yaml \
  checkout kitchen-real 1.0.0
~~~

**validate** prüft die veröffentlichten Datei-Checksummen und liest die deklarierten Formate. **export-bop** prüft Kamerakalibrierung, modellbezogene Posen und die zugehörigen PLY-Dateien. Die BOP-Ansicht exportiert vorhandene Modelle und Posen. Das Ergänzen fehlender 3D-Informationen erfordert eine dafür geeignete Quelle.

## Trainings-Collection zusammenstellen

Unter **Datensätze → Collection anlegen** lassen sich Dataset-Versionen, Formate, Splits und die Zielklassen auswählen. Die Oberfläche verwendet dieselben Annotation- und Leckageprüfungen wie `compose`. Für Stichprobenanteile, explizite Klassenabbildungen oder Sitzungsregeln steht die YAML-Konfiguration zur Verfügung.

~~~yaml
collection: breakfast_perception
task: object_detection
classes: [mug]
datasets:
  - id: kitchen-real
    version: 1.0.0
    format: yolo
    session_namespace: institute-kitchen
    class_mapping:
      coffee_mug: mug
  - id: breakfast-synthetic
    version: 1.2.0
    format: coco
    splits: [train]
annotation_policy:
  allow_ai_proposed: false
composition:
  training_images: 1000
  synthetic_fraction: 0.4
  ai_real_fraction: 0.0
  seed: 761
~~~

**groups** kann pro Mitglied eine Bilddatei einer Aufnahmesitzung zuordnen. **session_splits** weist ungeteilte Sitzungen einem Split zu. Verwende dieselbe **session_namespace** für mehrere Versionen derselben Aufnahmekampagne. Die Collection prüft Bildduplikate und Sitzungen auf Splitlecks. Sie behält die Testmenge bei und zieht nur den Trainingsanteil anhand der Quoten. Reale Validierungs- und Testbilder benötigen **human_verified**.

~~~sh
~/venvs/cram-env/bin/python -m cognitive_robot_abstract_machine.dataset_management --config storage.yaml \
  compose collection.yaml /data/runs/breakfast

~/venvs/cram-env/bin/python -m experiments.synthetic_perception \
  train /data/runs/breakfast --weights /data/models/yolo26n.pt --device cpu
~~~

Die exportierte Collection bietet COCO und YOLO. Die Bildpfade zeigen auf den lokalen Prüfsummen-Cache. Der Trainer speichert den Hash des Lockfiles, die Klassenreihenfolge und die verwendeten Trainingsparameter mit dem ausgewählten Checkpoint. Masken stehen über die COCO-Ansicht zur Verfügung.

## Annotation und Review

Unter **Annotation** in Perception Lab lassen sich Boxen auf realen Aufnahmen anlegen, bearbeiten, bestätigen oder als Modellvorschlag verwerfen. Ein bestätigtes Negativbild trägt eine leere Objektliste. Bekannte Testbilder sind schreibgeschützt. Die Oberfläche speichert Entscheidungen mit dem eingetragenen Namen im Annotationsjournal. Über **Bestätigte Annotationen veröffentlichen** entsteht eine neue COCO-Version im Dataset Manager. Diese Version lässt sich in einer Collection unter ihrer genauen Versionsnummer verwenden.

Mit **Paket übernehmen** reserviert eine Person eine frei wählbare Anzahl offener Bilder aus Training und Validierung. Die Reservierung liegt im gemeinsamen Annotationsjournal. Unter **Meine Aufnahmen** erscheinen die zugewiesenen Bilder. Bestätigen und Verwerfen schließen die Aufgabe, **Restpaket freigeben** macht die verbliebenen Bilder wieder verfügbar. Auf dem Bild oder Arbeitsbereich navigieren **D** und **F**. **Enter** bestätigt Boxen und **Umschalt+Enter** bestätigt ein Negativbild.

Im Menü **Bildpakete → Aktive Pakete** werden offene Reservierungen pro Person für die aktuelle Dataset-Version angezeigt. Ein Klick filtert die Bildliste auf diese Aufnahmen. Bilder im Paket einer anderen Person lassen sich ansehen.

Unter **Bestätigte Bilder** lassen sich bearbeitete Aufnahmen später wieder aufrufen und korrigieren. Die Anzeige nennt den Annotationsstatus und bei mehreren Splits die Zuordnung zu Training, Validierung oder Test.

Unter **Pre-Labeling und Klickbox** lässt sich ein registrierter YOLO-Detektor mit passenden Klassen wählen. Mit aktivierter Automatik läuft er beim Öffnen noch unannotierter Bilder. **YOLO für dieses Bild ausführen** zeigt Vorschläge für den aktuellen Entwurf. Die Anzeige meldet auch Läufe mit null Vorschlägen. **Klickbox mit SAM** verwendet einen Punkt im Bild als Prompt und fügt die daraus berechnete Box mit der ausgewählten Klasse zum Entwurf hinzu. Die mobile SAM-Variante verwendet `weights/mobile_sam.pt` neben der Webwurzel oder die mit `--sam-weights` angegebene Datei. Erst die Bestätigung schreibt die bearbeiteten Boxen ins Journal.

Mehrere Personen können dieselbe Instanz über getrennte SSH-Tunnel zum gemeinsamen Host nutzen. Im Browser öffnen alle `http://127.0.0.1:8767/perception/` und verwenden unterschiedliche Namen im Arbeitsbereich. Der Server lauscht auf Loopback. Die Namen im Journal sind Arbeitszuordnungen. Die Anmeldung erfolgt über den SSH-Zugang.

~~~sh
ssh -N -L 8767:127.0.0.1:8767 benutzer@perception-host
~~~

Der lokale Webserver liefert die bestehenden Berichte und die Schreib-API derselben Website aus.

~~~sh
~/venvs/cram-env/bin/python -m experiments.synthetic_perception.review_server \
  --root /pfad/zur/webwurzel --config /pfad/zur/warehouse.yaml --port 8767
~~~

Die Befehle **unannotated**, **annotations**, **submit-predictions**, **request-review** und **review** arbeiten auf einer exakten Dataset-Version. **predict** lädt ein lokal konfiguriertes Modell-Backend. Für vorhandene YOLO-Modelle steht der Adapter **experiments.synthetic_perception.annotation_backend:YoloProposalBackend** zur Verfügung. Andere Modelle implementieren **AnnotationBackend** und liefern dieselben Objekt-, Box-, Masken- und Posefelder.

**label-studio-tasks** erzeugt Aufgaben für Label Studio und fügt vorhandene Modellvorschläge hinzu. Mit **--send** wird die konfigurierte Instanz tatsächlich angesprochen. **label-studio-import --input export.json** übernimmt menschliche Bearbeitungen auch offline. Für API-Aufrufe wird **LABEL_STUDIO_API_KEY** aus der Umgebung gelesen. Die Projektkontrollen verwenden standardmäßig **image**, **label** und **polygon**. Die Bild-URL muss aus Label Studio erreichbar sein. Eine übernommene Bearbeitung bleibt menschlich annotiert, bis sie ausdrücklich verifiziert wird.

**export-reviews** friert bearbeitete Annotationen als COCO-Paket ein. Eine erneute Veröffentlichung verwendet eine neue Version. Der Trainingszustand alter Versionen bleibt dadurch nachvollziehbar. KI-Vorschläge und automatisch geprüfte Vorschläge können je nach Policy als Trainingsdaten verwendet werden. Reale Holdouts verwenden weiterhin menschlich verifizierte Annotationen.

**CaptureBuffer** sammelt unsichere und fehlgeschlagene Beobachtungen für die Annotation. Die Aufnahmesitzung und der optionale SDT-Kontext bleiben erhalten. **QualificationPolicy** prüft die geforderten Werte für reale Genauigkeit und Inferenzzeit vor einer separaten Freigabe am Roboter. Die Bibliothek führt keine Modellbereitstellung durch.

### In mehreren Bildrunden trainieren

1. Für einen neuen Anwendungsfall die erste Bildrunde als Dataset-Version importieren, in Perception Lab annotieren und die bestätigten Bilder als neue Version veröffentlichen.
2. Aus der bestätigten Version eine Trainings-Collection zusammenstellen und das erste YOLO-Modell per CLI trainieren. Das Training registriert den Checkpoint im Modellkatalog.
3. Die nächste Bildrunde als eigene Dataset-Version importieren. Unter **Pre-Labeling und Klickbox** den trainierten YOLO-Checkpoint auswählen. Vorschläge für einzelne Bilder ausführen oder die Automatik für offene Bilder einschalten.
4. Die Vorschläge prüfen, korrigieren und bestätigen. Die zweite bestätigte Bildrunde veröffentlichen und beide bestätigten Versionen in einer neuen Collection fürs nächste Training kombinieren. Die unabhängigen Testbilder für den Vergleich der Modellstände beibehalten.

## Inferenzzeit

Die Perception-Benchmarks schreiben je Split den Median und das 90. Perzentil der CPU-Zeit pro Einzelbild als **inference_latency** in die Metriken. Die Messung umfasst Vorverarbeitung, Modellaufruf und Nachverarbeitung. Dateizugriff und Metrikberechnung liegen außerhalb der Messung. Die ersten fünf Aufrufe dienen zum Aufwärmen. Stichprobengröße und Torch-Threadzahl stehen in den Ergebnissen.

## Modellkatalog

Ein Training hinterlegt die archivierten Gewichte, die Trainings-Collection und ihre Eingabeversionen sowie die verfügbaren Metriken. Nachfolgende Benchmarks ergänzen Auswertungen zu demselben Checkpoint. Der Score-Verlauf vergleicht ausschließlich identische Testkohorten. Deren Identität enthält die Bild- und Label-Checksummen, die Klassenreihenfolge und das Bewertungsverfahren.

~~~sh
~/venvs/cram-env/bin/python -m experiments.synthetic_perception \
  models /data/perception/vga-001
~~~

Der Befehl erzeugt den Modellkatalog unter **models/index.html** der vorhandenen Website. Standardmäßig erfasst er die Experimente im übergeordneten Verzeichnis. Über **model_workspace** in der Experimentkonfiguration lässt sich der gemeinsame Arbeitsbereich angeben. Künftige Experimentberichte in diesem Arbeitsbereich aktualisieren den Katalog automatisch. Von einem Datensatzbericht öffnet **Modelle für diesen Datensatz** die vorgefilterte Ansicht. In der Gesamtansicht lassen sich Aufgabe, Quelle und Testkohorte wählen sowie Gewichte herunterladen.
