# Polylode User Guide

**English** · [繁體中文](zh-TW/guide.md) · [README](../README.md)

Polylode turns the character models of games installed on your PC into textured, rigged `.glb`, FBX and Blender files. It reads Arknights: Endfield, Girls' Frontline 2: Exilium, Wuthering Waves and Silver Palace. Follow the steps in order the first time.

[![Introduction video: from finding a game to the finished file, in about a minute](../Description/Images/intro_en.jpg)](../Description/Videos/intro_en.mp4)

*Introduction video: from finding a game to the finished file, in about a minute*

<a id="download"></a>

## 1. Download and start

1. **Download**  
   Take `Polylode-<version>-windows-x64.zip` from [the latest release](https://github.com/Jeffrey-Tool-Projects/Polylode/releases/latest).
2. **Unzip and run `Polylode.exe`**  
   Any folder will do. Nothing is installed, and the tools it uses are in the folder.

> [!NOTE]
> You need 64-bit Windows 10 or 11. Blender 4.x or 5.x is needed only for `.blend` files. The window follows your Windows language; change it under **Settings → Language**.

<a id="settings"></a>

## 2. Set up your games

Open **Settings**. Every change is saved at once.

![The settings page](../Description/Images/settings.png)

*Each path says whether it was found*

1. **Choose the output folder**  
   Exported models go to `<output folder>\<game>\<model id>\`.
2. **Tick the export formats**  
   If you are not sure, keep `.glb`. [Use the files](#open) compares them.
3. **Press Find games in Steam**  
   It fills in the games it finds and leaves the paths you set alone. For a game from another launcher, press **Browse…**. The game's folder, the one above it and the one inside it all work.

> [!NOTE]
> You can skip this page. A scan asks for whatever it needs, and an empty tool field uses the tool that comes with Polylode.

<a id="games"></a>

## 3. AES keys (Wuthering Waves and Silver Palace)

These two games encrypt their archives. Polylode needs the keys for your version of the game, and it does not come with them. A keys file is a JSON file with `mainKey` and `dynamicKeys`.

1. **If you have a keys file**  
   Put it in Downloads, Documents or Desktop, beside the program, in `%LOCALAPPDATA%\Polylode`, or in the install folder. Polylode finds it by itself. For Silver Palace the file name must contain `silver`.
2. **If Polylode finds none, it asks**  
   Choose the file, or paste the key: `0x` and 64 hexadecimal digits, or the whole JSON. It is remembered.
3. **Wuthering Waves only: let Polylode look for them**  
   **Discover AES keys** searches your own game files; not every game version works. **Download public AES keys…** fetches them from a third-party project after you agree. Both check the keys against your install before saving them.

> [!NOTE]
> Silver Palace may also need a `.usmap` mappings file for some versions. You set it in **Settings**; it is optional.

<a id="scan"></a>

## 4. Scan

Open a game's page and press **Scan install**.

![Scanning an install](../Description/Images/scan.png)

*The bar shows the current step and how far it is*

| Game | The first scan |
|---|---|
| Arknights: Endfield | Builds an index of the install in batches: tens of minutes. If you stop, the next scan carries on from there. |
| Girls' Frontline 2: Exilium | Indexes the game's bundles: a few minutes. |
| Wuthering Waves | Reads the character tables out of the archives. |
| Silver Palace | Opens the encrypted archives and checks each character's parts. |

- Later scans are quick until the game updates. Scan again after an update.
- The list is kept and shown at the next start, with the date it was made.
- **Stop scan** ends a scan part way. The earlier list stays until a new scan is done.

<a id="preview"></a>

## 5. Preview

![The model list and a preview](../Description/Images/preview.png)

*The list on the left, the model on the right*

1. **Find the model**  
   Type a character, outfit or id in the search box.
2. **Select its row and press Preview**  
   You can also double-click it or press <kbd>Enter</kbd>. The first preview converts the model, which takes seconds to a few minutes. After that, selecting the row shows it at once.
3. **Look around**  
   <kbd>Left-drag</kbd> turns, <kbd>right-drag</kbd> pans, the <kbd>wheel</kbd> zooms.

Under the view:

| Control | What it does |
|---|---|
| **Poses** | Switches between the character's display poses. Shown only when it has some. |
| **Expressions** | Holds an expression over the pose. Shown only when it has some. |
| **Shading** | Studio light, or an approximation of the game's own look. |
| **Save GLB as…** | Saves the previewed file as it is, without the preview's light or the current pose. |
| **Convert again** | Makes the preview anew. Use it after Polylode or the game is updated. The old preview stays until the new one is done. |

<a id="export"></a>

## 6. Export

1. **Tick the models**  
   <kbd>Space</kbd> ticks the selected rows. **Select all** ticks what the search shows, and **Ticked only** lists what you have chosen.
2. **Press Export ticked models**  
   The line beside the button shows the formats and the folder; **Change…** opens those settings.
3. **Follow the queue**  
   It opens at the bottom of the window with the log beside it. **Queue and log** shows or hides both.

![Models being exported](../Description/Images/export.png)

*The queue on the left, the log on the right*

| Mark | Meaning | What you can do |
|---|---|---|
| ⏳ ▶ | Waiting, running | Right-click to stop that one, or **Stop all** |
| ✓ | Written | Double-click to open it in the viewer; right-click to open its folder |
| ✗ | Failed; the log says why | Right-click to copy the error, or **Retry failed** |
| ⊘ | Stopped by you | **Retry failed** queues it again |

One failed model does not stop the others. Closing the window while something runs asks first.

<a id="open"></a>

## 7. Use the files

| Format | Choose it for | What it holds |
|---|---|---|
| `.glb` | Web viewers and any 3D program | What the preview shows: textures, skeleton, shape keys, poses and expressions. |
| FBX | Blender, Unity, Maya | Also the hidden parts, such as lower detail levels and other versions of a part. Show them when you need them. |
| `.blend` | Blender | As the FBX, with material layers kept as real layers. |

- **Keep the files beside an FBX.** The `.islandlife.json` file and the `textures` folder hold what FBX cannot: the bone table, material values and the other textures.
- **Character shading.** Silver Palace exports also write a `.shaders` folder and, with Blender set, a `.shaded.blend`. For the other games you can turn this on in **Settings**; it adds minutes to each model.
- **Materials** follow the rules in each game's own shaders. A material that cannot be drawn is made invisible and named in the log.

<a id="viewer"></a>

## 8. Model viewer

![The model viewer](../Description/Images/viewer.png)

*The files on the left, their contents on the right*

- **Open a model:** pick one from your output folder, press **Open file…**, or drop a file anywhere in the window. It opens `.glb`, `.gltf`, `.fbx` and `.obj`. You can also set `Polylode.exe` as the "Open with" program for them.
- **Look at it:** **Front**, **Back**, **Left**, **Right** and **Top** turn it. **Wireframe**, the background button and **Light** change how it is drawn.
- **Read it:** **File contents** shows or hides what a glTF holds. A file written by older rules is marked, so you know to export it again.
- **Delete:** **Delete…** moves the selected models and the files beside them to the recycle bin. <kbd>Ctrl</kbd>- or <kbd>Shift</kbd>-click selects several.

<a id="share"></a>

## 9. Share on the web and Discord

Discord cannot show a 3D model. Polylode publishes each model as a web page in your own GitHub account instead: anyone can turn the model in a browser, and in Discord the link shows as a card with its picture.

> [!WARNING]
> Everything you share is public, the model file included. The models come from games, so make sure you may share them.

1. **Press Share on GitHub Pages…**  
   Open a `.glb` in the model viewer, or select several. Polylode names the public addresses and asks before going on.
2. **Sign in to GitHub (first time only)**  
   Your browser opens and Polylode shows a short code, already copied. Paste it and authorize Polylode. It asks only to write public repositories, and keeps the authorization encrypted on this computer.
3. **Turn Pages on (first time only)**  
   If Polylode offers **Open Pages settings**, open it and choose **Deploy from a branch**, `main`, `/ (root)`, then Save.
4. **Paste the link**  
   It is already copied: `https://<account>.github.io/polylode-models/models/<name>/`. A new page takes a minute or two to appear.

- The models are in the public repository `polylode-models` in your account. Sharing a model again replaces its page.
- Only `.glb` files up to 100 MB can be shared. A file over 12 MB needs Git installed.
- If you delete a model's folder on GitHub, press **Update the site's list**.
- To forget the sign-in, use **Settings → GitHub account → Sign out**. To revoke it, use Applications in GitHub's settings.
- If you already have a Pages site, set **GitHub Pages site folder** to its local clone. Polylode then commits there and pushes with Git.

<a id="activity"></a>

### Turn a model inside Discord (Discord Activity)

A Discord Activity lets people turn your shared models without leaving Discord. You need your own Discord application, and you set it up once.

1. **Connect the application to your site**  
   In the Discord Developer Portal, open **Activities → URL Mappings** and map the root `/` to `<account>.github.io/polylode-models`, without `https://`.
2. **Turn Activities on**  
   Use **Activities → Settings → Enable Activities**. Under **Installation**, tick User Install and Guild Install.
3. **Give Polylode the ID**  
   Copy the **Application ID** into **Settings → Discord Activity** and share any model once more. The Activity is then in Discord's Activities menu.

<a id="reference"></a>

## 10. Settings and keys

| Setting | What it does |
|---|---|
| Poses, Expressions | Written into the `.glb`. Turn them off for smaller files. |
| Silver Palace — include character shaders and textures | On by default. Writes the `.shaders` folder. |
| Other games — include Blender character shaders | Off by default. Takes minutes for each model. |
| Exports at once | 1 to 4, two by default. Each one uses its own memory and CPU. |
| Blender executable | Needed for `.blend`. When it is set, every exported file is also checked in Blender. |

| Key | What it does |
|---|---|
| <kbd>Space</kbd> | Tick or untick the selected rows |
| <kbd>Enter</kbd> | Preview the selected row |
| <kbd>F5</kbd> | Scan; in the viewer, refresh the list |
| <kbd>Ctrl</kbd>+<kbd>F</kbd> | Search |
| <kbd>Ctrl</kbd>+<kbd>J</kbd> | Show or hide the queue and the log |
| <kbd>Ctrl</kbd>+<kbd>1</kbd> … <kbd>9</kbd> | Change the page |
| <kbd>Ctrl</kbd>+<kbd>,</kbd> | Open the settings |

Settings and caches are in `%LOCALAPPDATA%\Polylode`.

<a id="trouble"></a>

## 11. Troubleshooting

| What you see | What to do |
|---|---|
| A dialog asks for a file before a scan, preview or export | A required file was not found. For Wuthering Waves and Silver Palace it is the [AES keys file](#games). |
| "“…” is not set" or "“…” does not exist" | Correct that path in **Settings**. |
| No `.blend` file | Set the Blender executable in **Settings**. |
| A preview and an export look different | One is older. Press **Convert again** and export the model again. |
| "This model needs data from a damaged game file" | One of the game's own files is not what its index says. Repair it with Steam's "Verify integrity of game files" or the official launcher, then press **Scan again**. |
| "cannot be drawn, made invisible" in the log | That material could not be written as the game draws it. The rest of the model is fine. |
| "This file's size could not be measured" | Nothing with a size was found in the file. It is shown at the origin; zoom with the wheel. |
| A shared link shows no card or page | Wait a minute or two. If it stays away, check that Pages is on and the repository is public. |
| "git push failed" | Sign in to GitHub in Git, for example with Git Credential Manager, and check that you can push yourself. |
| "The site folder's origin is not a GitHub repository" | The site folder must be a clone of a GitHub repository. |
| Anything else | Open **Queue and log**. It keeps every line the job printed, and **Copy log** copies them for a [report](https://github.com/Jeffrey-Tool-Projects/Polylode/issues). |
