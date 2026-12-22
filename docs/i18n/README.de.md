# Polylode

[English](../../README.md) · [繁體中文](README.zh-TW.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md) · [Français](README.fr.md) · **Deutsch**

**[Neueste Version herunterladen](https://github.com/Jeffrey-Tool-Projects/Polylode/releases/latest)** ·
**[Schritt-für-Schritt-Anleitung (Englisch)](../guide.md)** ·
[Aus dem Quellcode bauen](#aus-dem-quellcode-bauen)

## Beschreibung

Polylode liest die Charaktermodelle der auf deinem PC installierten Spiele und schreibt sie als texturierte, geriggte Dateien:
glTF (`.glb`), FBX und Blender (`.blend`). Es ist ein Windows-Desktopprogramm: Spiel scannen, Modell in 3D ansehen, die
gewünschten ankreuzen und exportieren.

[![Einführungsvideo](../../Description/Images/intro_en.webp)](../../Description/Videos/intro_en.mp4)

**[▶ Einführungsvideo ansehen](../../Description/Videos/intro_en.mp4)** — Vom Finden eines Spiels bis zur fertigen Datei, in etwa einer Minute.

| | |
|---|---|
| ![Scan einer Installation](../../Description/Images/scan.png) | ![Die Modellliste und die 3D-Vorschau](../../Description/Images/preview.png) |
| *Scan einer Installation* | *Die Modellliste und die 3D-Vorschau* |
| ![Export mehrerer Modelle](../../Description/Images/export.png) | ![Der Modellbetrachter](../../Description/Images/viewer.png) |
| *Export mehrerer Modelle* | *Der Modellbetrachter* |

Die Oberfläche gibt es auf Englisch, Chinesisch (traditionell und vereinfacht), Japanisch und Koreanisch. Diese Seite nennt die
englischen Beschriftungen.

## Unterstützte Spiele

| Spiel | Was du bekommst | Was du brauchst |
|---|---|---|
| Arknights: Endfield | Alle spielbaren Charaktere | Die Installation |
| Girls' Frontline 2: Exilium | Die Outfits aller spielbaren Charaktere | Die Installation |
| Wuthering Waves | Die Anzeigemodelle aller spielbaren Charaktere | Die Installation und eine AES-Schlüsseldatei |
| Silver Palace | Die Modelle aller spielbaren Charaktere | Die Installation und eine AES-Schlüsseldatei; eine `.usmap`-Datei ist optional |
| Vorhandene Konvertierungen | Fertige Modelle in `*_Converted`-Ordnern | Diese Ordner; jede Datei wird nach Prüfung ihrer SHA-256 kopiert |

Polylode enthält weder Spieldateien noch Schlüssel.

## Erste Schritte

Du brauchst Windows 10 oder 11 mit 64 Bit. Blender 4.x oder 5.x wird nur für `.blend` benötigt.

1. **Herunterladen.** Lade `Polylode-<Version>-windows-x64.zip` von
   [Releases](https://github.com/Jeffrey-Tool-Projects/Polylode/releases), entpacke es an einem beliebigen Ort und starte
   `Polylode.exe`. Es wird nichts installiert, und alles Nötige liegt im Ordner.
2. **Spiele finden.** Öffne **Settings**, wähle einen Ausgabeordner und klicke auf **Find games in Steam**, oder wähle die
   Installation selbst aus.
3. **Scannen.** Öffne die Seite eines Spiels und klicke auf **Scan install**. Nur der erste Scan eines Spiels dauert lange; die
   Liste bleibt erhalten und erscheint beim nächsten Start wieder.
4. **Vorschau.** Wähle eine Zeile und klicke auf **Preview**. Ziehen mit der linken Maustaste dreht, mit der rechten verschiebt,
   das Mausrad zoomt.
5. **Exportieren.** Kreuze die Modelle an und klicke auf **Export ticked models**. Die Dateien liegen in
   `<Ausgabeordner>\<Spiel>\<Modell-ID>\`.

## Bedienung

### Scannen

| Spiel | Der erste Scan |
|---|---|
| Arknights: Endfield | Baut in Teilen einen Index der Installation auf: mehrere zehn Minuten. Du kannst jederzeit abbrechen, der nächste Scan macht weiter |
| Girls' Frontline 2 | Indiziert die Spieldateien: einige Minuten |
| Wuthering Waves | Liest die Charaktertabellen aus den Archiven |
| Silver Palace | Öffnet die verschlüsselten Archive und prüft die Teile jedes Charakters |

Spätere Scans verwenden das wieder, bis das Spiel aktualisiert wird. **Stop scan** bricht einen Scan ab; die bisherige Liste
bleibt, bis ein neuer Scan fertig ist.

### AES-Schlüssel

Die Archive von Wuthering Waves und Silver Palace sind verschlüsselt. Polylode braucht die Schlüssel für deine Spielversion: eine
JSON-Datei mit `mainKey` und `dynamicKeys`. Vor dem ersten Scan, der ersten Vorschau oder dem ersten Export sucht es sie neben dem
Programm, in `%LOCALAPPDATA%\Polylode`, im Installationsordner und dem darüber sowie in Downloads, Dokumente und auf dem Desktop.
Findet es keine, bittet es dich, eine Datei zu wählen oder einen Schlüssel einzufügen.

Die Seite von Wuthering Waves bietet zwei weitere Wege: **Discover AES keys** durchsucht deine eigenen Spieldateien (nicht bei
jeder Version erfolgreich), und **Download public AES keys…** holt sie nach deiner Zustimmung aus einem Projekt Dritter. Beide
prüfen die Schlüssel an deiner Installation, bevor sie gespeichert werden.

### Vorschau

Die erste Vorschau konvertiert das Modell, das dauert Sekunden bis einige Minuten; danach öffnet es sich sofort. Charaktere mit
Posen oder Ausdrücken haben dafür je ein Menü, und ein Ausdruck wird über der gewählten Pose gehalten. **Shading** wechselt
zwischen Studiolicht und einer Annäherung an das Aussehen im Spiel. **Save GLB as…** speichert die Datei, und **Convert again**
erstellt sie nach einem Update von Polylode oder dem Spiel neu.

### Exportieren

Warteschlange und Protokoll öffnen sich beim Start, und mehrere Modelle werden gleichzeitig konvertiert (**Settings → Exports at
once**).

- **Stop all** und **Retry failed** wirken auf die ganze Warteschlange; ein Rechtsklick auf eine Zeile nur auf diese.
- Warum ein Modell fehlgeschlagen ist, steht im Protokoll. Die anderen laufen weiter.
- Ein Doppelklick auf ein fertiges Modell öffnet es im Betrachter.

| Taste | Wirkung | Taste | Wirkung |
|---|---|---|---|
| Leertaste | Gewählte Zeilen ankreuzen | F5 | Scannen |
| Eingabe | Vorschau | Strg+J | Warteschlange und Protokoll ein- oder ausblenden |
| Strg+F | Suchen | Strg+1 … Strg+9 | Seite wechseln |

### Ansehen und teilen

Der **Model viewer** listet die Modelle in deinem Ausgabeordner und öffnet jede `.glb`-, `.gltf`-, `.fbx`- oder `.obj`-Datei. Zieh
eine Datei irgendwo ins Fenster, oder nutze `Polylode.exe` als Programm unter „Öffnen mit“. Er bietet feste Ansichten, ein
Drahtgitter, hellen oder dunklen Hintergrund und eine Liste dessen, was ein glTF enthält.

**Share on GitHub Pages…** veröffentlicht `.glb`-Dateien als Webseiten in deinem eigenen GitHub-Konto, wo jeder das Modell im Browser
drehen kann. In Discord erscheint der Link als Karte mit dem Bild des Modells, und die Seite kann auch als Discord Activity laufen.
Alles, was du teilst, ist öffentlich; stell also sicher, dass du es teilen darfst. Die Schritte stehen in der
[Anleitung](../guide.md#share).

## Was die Dateien enthalten

| Format | Enthält | Geeignet für |
|---|---|---|
| `.glb` | Die im Spiel sichtbaren Teile mit Skelett, Shape Keys, Posen, Ausdrücken und eingebetteten Texturen | Web-Betrachter und jedes 3D-Programm |
| FBX | Dasselbe Modell mit seinen verborgenen Teilen (niedrigere Detailstufen, andere Fassungen eines Teils), eingebetteten Texturen und einer Datendatei `.islandlife.json` | Blender, Unity, Maya |
| `.blend` | Wie FBX, mit Materialebenen als echten Ebenen | Blender |

- `.glb` und FBX schreibt Polylode selbst. Ist Blender eingestellt, wird jede Datei dort zur Kontrolle wieder eingelesen.
- Materialien folgen den Regeln aus den Shadern des jeweiligen Spiels: Ausschnitte, Transparenz, Augenglanz und Leuchten. Effekte,
  die diese Formate nicht aufnehmen können, werden in die Texturen eingerechnet.
- `.islandlife.json` enthält, was nicht in FBX passt: die Tabelle der humanoiden Knochen, die ursprünglichen Materialwerte sowie die
  Schwungketten und ihre Kollisionskörper. Ein Wert, den das Spiel nicht liefert, wird als fehlend vermerkt, nie geraten.
- Exporte aus Silver Palace enthalten außerdem einen Ordner `.shaders` mit den Texturen und der Charakterschattierung für Blender. Für
  die anderen Spiele lässt sich das in Settings einschalten.

## Wenn etwas nicht klappt

| Was du siehst | Was zu tun ist |
|---|---|
| Vor einem Scan, einer Vorschau oder einem Export wird nach einer Datei gefragt | Eine nötige Datei fehlt. Bei Wuthering Waves und Silver Palace ist es die AES-Schlüsseldatei: Wähle sie aus oder füge den Schlüssel ein |
| „… is not set“ oder „… does not exist“ | Korrigiere diesen Pfad in **Settings** |
| Keine `.blend`-Datei | Gib in **Settings** die ausführbare Datei von Blender an |
| Das Spiel wurde aktualisiert | Scanne es erneut und nutze **Convert again** für alte Vorschauen |
| Etwas anderes | Öffne **Queue and log**: Dort steht jede Zeile, die der Vorgang ausgegeben hat |

Einstellungen und Caches liegen in `%LOCALAPPDATA%\Polylode`.

## Aus dem Quellcode bauen

Du brauchst Windows und Python 3.14. Für das gepackte Programm brauchst du außerdem den C++-Compiler von Visual Studio und eine
.NET-10-Laufzeit.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m polylode.extractor                # aus dem Quellcode starten
.venv\Scripts\python -m pytest tests                      # Tests
.venv\Scripts\python build.py --dotnet <dotnet-Ordner>    # dist\Polylode\Polylode.exe, dann der Selbsttest
```

`build.py` ersetzt `dist\Polylode`. Das gepackte Programm braucht auch den Unreal-Engine-Leser, den du vorher mit
[`tools/wuwa_cli`](../../tools/wuwa_cli/README.md) baust.

> [!WARNING]
> Liegt `silverpalace-keys.json` neben `build.py`, kopiert der Build die Datei im Klartext ins Paket. Gib dieses Paket an niemanden
> weiter.

Entwickelt wird auf `dev`. Ein Push auf `main` baut und veröffentlicht eine Version.

| Dokument (auf traditionellem Chinesisch) | Inhalt |
|---|---|
| [docs/architecture.md](../architecture.md) | Wie das Programm aufgebaut ist |
| [docs/tools.md](../tools.md) | Befehlszeilen, Ordner, Bauen und Prüfen sowie ein Verzeichnis der übrigen Notizen |
| [docs/TODO.md](../TODO.md) | Was noch offen ist |

## Lizenz und Inhalte

Polylode steht unter der GNU LGPL 2.1 ([LICENSE](../../LICENSE)), das mitgelieferte AnimeStudio unter MIT
([tools/AnimeStudio/LICENSE](../../tools/AnimeStudio/LICENSE)). Es konvertiert Dateien aus den Installationen auf deinem eigenen
Rechner, und nichts verlässt ihn, solange du es nicht teilst. Nutze es nur mit Spielen, die dir gehören, und beachte ihre
Bedingungen. Die Screenshots zeigen Modelle aus den eigenen Installationen des Autors.
