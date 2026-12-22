# Polylode

**English** · [繁體中文](docs/i18n/README.zh-TW.md) · [简体中文](docs/i18n/README.zh-CN.md) · [日本語](docs/i18n/README.ja.md) · [한국어](docs/i18n/README.ko.md) · [Español](docs/i18n/README.es.md) · [Français](docs/i18n/README.fr.md) · [Deutsch](docs/i18n/README.de.md)

**[Download the latest release](https://github.com/Jeffrey-Tool-Projects/Polylode/releases/latest)** ·
**[Step-by-step user guide](docs/guide.md)** ·
[Build from source](#building-from-source)

## Description

Polylode reads the character models out of the games installed on your PC and writes them as textured, rigged files:
glTF (`.glb`), FBX and Blender (`.blend`). It is a Windows desktop program: scan a game, look at a model in 3D, tick the
ones you want and export them.

[![Introduction video](Description/Images/intro_en.webp)](Description/Videos/intro_en.mp4)

**[▶ Watch the introduction video](Description/Videos/intro_en.mp4)** — The whole way from finding a game to the finished file, in about a minute.

| | |
|---|---|
| ![Scanning an install](Description/Images/scan.png) | ![The model list and the 3D preview](Description/Images/preview.png) |
| *Scanning an install* | *The model list and the 3D preview* |
| ![Exporting several models](Description/Images/export.png) | ![The model viewer](Description/Images/viewer.png) |
| *Exporting several models* | *The model viewer* |

## Supported games

| Game | What you get | What you need |
|---|---|---|
| Arknights: Endfield | Every playable character | The install |
| Girls' Frontline 2: Exilium | Every playable character's outfits | The install |
| Wuthering Waves | Every playable character's display models | The install and an AES keys file |
| Silver Palace | Every playable character's models | The install and an AES keys file; a `.usmap` mappings file is optional |
| Existing conversions | Finished models in `*_Converted` folders | Those folders; each file is copied after its SHA-256 is checked |

Polylode contains no game files and no keys.

## Getting started

You need 64-bit Windows 10 or 11. Blender 4.x or 5.x is needed only for `.blend`.

1. **Download** `Polylode-<version>-windows-x64.zip` from
   [Releases](https://github.com/Jeffrey-Tool-Projects/Polylode/releases), unzip it anywhere and run `Polylode.exe`.
   Nothing is installed, and everything it needs is in the folder.
2. **Find your games.** Open **Settings**, choose an output folder and press **Find games in Steam**, or browse to an
   install yourself.
3. **Scan.** Open a game's page and press **Scan install**. The first scan of a game is the slow one; the list is kept
   and shown again at the next start.
4. **Preview.** Select a row and press **Preview**. Left-drag turns the model, right-drag pans, the wheel zooms.
5. **Export.** Tick the models and press **Export ticked models**. The files are in
   `<output folder>\<game>\<model id>\`.

## Using Polylode

### Scanning

| Game | The first scan |
|---|---|
| Arknights: Endfield | Builds an index of the install in batches: tens of minutes. Stop it whenever you like; the next scan carries on |
| Girls' Frontline 2 | Indexes the game's bundles: a few minutes |
| Wuthering Waves | Reads the character tables out of the archives |
| Silver Palace | Opens the encrypted archives and checks each character's parts |

Later scans reuse that work until the game updates. **Stop scan** ends a scan part way, and the earlier list stays until
a new scan is done.

### AES keys

The archives of Wuthering Waves and Silver Palace are encrypted. Polylode needs the keys for your version of the game: a
JSON file with `mainKey` and `dynamicKeys`. Before the first scan, preview or export it looks for one beside the program,
in `%LOCALAPPDATA%\Polylode`, in and above the install folder, and in Downloads, Documents and Desktop. If it finds none,
it asks you to choose a file or paste a key.

The Wuthering Waves page has two more ways: **Discover AES keys** searches your own game files (not every version works),
and **Download public AES keys…** fetches them from a third-party project once you agree. Both check the keys against
your install before saving them.

### Previewing

The first preview of a model converts it, which takes seconds to a few minutes; after that it opens at once. Characters
with poses or expressions have a menu for each, and an expression is held over the pose you chose. **Shading** switches
between studio light and an approximation of the game's own look. **Save GLB as…** saves the previewed file, and
**Convert again** makes it anew after you update Polylode or the game.

### Exporting

The queue and the log open when an export starts, and several models are converted at once (**Settings → Exports at
once**).

- **Stop all** and **Retry failed** act on the whole queue; right-click a row to act on that one.
- A failed model says why in the log. The other models carry on.
- Double-click a finished model to open it in the viewer.

| Key | Does | Key | Does |
|---|---|---|---|
| Space | Tick the selected rows | F5 | Scan |
| Enter | Preview | Ctrl+J | Show or hide the queue and log |
| Ctrl+F | Search | Ctrl+1 … Ctrl+9 | Change the page |

### Viewing and sharing

The **Model viewer** lists the models in your output folder and opens any `.glb`, `.gltf`, `.fbx` or `.obj`. Drop a file
anywhere in the window, or make `Polylode.exe` your "Open with" program. It has fixed views, a wireframe, a light or dark
background and a list of what a glTF holds.

**Share on GitHub Pages…** publishes `.glb` files as web pages in your own GitHub account, where anyone can turn the model
in a browser. In Discord the link shows as a card with the model's picture, and the site can also run as a Discord
Activity. Everything you share is public, so make sure you may share it. The
[user guide](docs/guide.md#share) has the steps.

## What the files hold

| Format | Holds | Good for |
|---|---|---|
| `.glb` | The parts the game shows, with skeleton, shape keys, poses, expressions and embedded textures | Web viewers and any 3D program |
| FBX | The same model with its hidden parts (lower detail levels, other versions of a part), embedded textures and a `.islandlife.json` data file | Blender, Unity, Maya |
| `.blend` | As the FBX, with material layers kept as real layers | Blender |

- `.glb` and FBX are written by Polylode itself. With Blender set, every file is also read back in it as a check.
- Materials follow the rules read out of each game's own shaders: cut-outs, transparency, eye highlights and emission.
  Effects those formats cannot hold are baked into the textures.
- The `.islandlife.json` file holds what FBX cannot: the human-bone table, native material values, swing chains and their
  colliders. A value the game does not give is written as missing, never guessed.
- Silver Palace exports also include a `.shaders` folder with the textures and Blender character shading. For the other
  games, turn it on in Settings.

## If something goes wrong

| What you see | What to do |
|---|---|
| A dialog asks for a file before a scan, preview or export | A required file was not found. For Wuthering Waves and Silver Palace it is the AES keys file: choose it or paste the key |
| "… is not set" or "… does not exist" | Correct that path in **Settings** |
| No `.blend` file | Set the Blender executable in **Settings** |
| A game was updated | Scan it again, and use **Convert again** for old previews |
| Anything else | Open **Queue and log**: it keeps every line the job printed |

Settings and caches are in `%LOCALAPPDATA%\Polylode`.

## Building from source

You need Windows, Python 3.14 and, for the packaged program, Visual Studio's C++ compiler and a .NET 10 runtime.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m polylode.extractor                # run it from the checkout
.venv\Scripts\python -m pytest tests                      # tests
.venv\Scripts\python build.py --dotnet <dotnet folder>    # dist\Polylode\Polylode.exe, then its self-test
```

`build.py` replaces `dist\Polylode`. The packaged program also needs the Unreal Engine reader, which you build first with
[`tools/wuwa_cli`](tools/wuwa_cli/README.md).

> [!WARNING]
> If `silverpalace-keys.json` is beside `build.py`, the build copies it into the package in plain text. Do not give that
> package to anyone.

Work goes to `dev`. A push to `main` builds and publishes a release.

| Document | About |
|---|---|
| [docs/architecture.md](docs/architecture.md) | How the program is put together |
| [docs/tools.md](docs/tools.md) | Command lines, folders, build and checks, and an index of the other notes |
| [docs/TODO.md](docs/TODO.md) | What is still open |

The developer documents are in Traditional Chinese.

## License and content

Polylode is under the GNU LGPL 2.1 ([LICENSE](LICENSE)); the AnimeStudio it carries is MIT
([tools/AnimeStudio/LICENSE](tools/AnimeStudio/LICENSE)). It converts files from the installs on your own computer, and
nothing leaves it unless you share it. Use it only with games you own, and respect their terms. The screenshots show
models converted from the author's own installs.
