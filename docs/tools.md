# 開發者參考

命令列、資料夾、建置與檢查。程式怎麼分工見 [`architecture.md`](architecture.md)。
文中的 §7.x 是 IslandLife 的逐節紀錄（`docs/updates/`），量測的證據留在那裡。

| 想知道 | 看 |
|---|---|
| 給使用者的教學與介紹影片 | [`zh-TW/guide.md`](zh-TW/guide.md)、[`../Description/Videos/intro_zh_TW.mp4`](../Description/Videos/intro_zh_TW.mp4) |
| 視窗、佇列、預覽、檢視器、分享怎麼運作 | [`app.md`](app.md) |
| `.glb`、FBX、`.blend`、旁檔、姿勢與表情 | [`formats.md`](formats.md) |
| 旁檔的擺動鏈與碰撞體、姿勢修正 | [`sidecar_physics.md`](sidecar_physics.md)、[`sidecar_rbf.md`](sidecar_rbf.md) |
| 終末地的對照表、特效與眼睛烘焙 | [`games/endfield.md`](games/endfield.md) |
| GF2 的網格補回、可見部件、姿勢 | [`games/gf2.md`](games/gf2.md) |
| 鳴潮的組合、覆蓋率、皮膚帶、毛絲、眼睛 | [`games/wuthering_waves.md`](games/wuthering_waves.md) |
| 白銀之城的封存檔、組合與著色 | [`games/silver_palace.md`](games/silver_palace.md) |
| Unreal 讀取器怎麼建 | [`tools/wuwa_cli/README.md`](../tools/wuwa_cli/README.md) |
| 還沒做完的事 | [`TODO.md`](TODO.md) |

## 命令列

`python -m polylode.extractor` 開視窗；打包版是 `Polylode.exe`，參數相同。後面接一個模型檔時，直接在檢視器開啟它。

| 參數 | 用途 |
|---|---|
| `--scan <來源> <settings.json>` | 掃描，每個模型印一行 `MODEL <json>` |
| `--run-job <job.json>` | 匯出或預覽一個模型 |
| `--selftest <報告.json>` | 自我檢查，失敗時結束碼 1 |
| `--discover-wuwa-keys <settings.json>` | 從本機的鳴潮程式找 AES 金鑰 |
| `--download-wuwa-keys <settings.json>` | 下載公開的鳴潮金鑰並驗證 |
| `--share <網站資料夾> <activity> <模型.glb>…` | 分享到本機複本所屬的 Pages 網站 |
| `--share-github <activity> <模型.glb>…` | 用 GitHub 帳號分享 |
| `--tidy <網站資料夾>`、`--tidy-github` | 依網站上還在的模型重寫首頁與清單 |
| `--view-host`、`--worker`、`--pose-frames` | 程式自己另開的行程，不直接使用 |

來源的識別碼是 `endfield`、`gf2`、`wuwa`、`silver_palace`、`converted`。

工作以一行一則的格式輸出 UTF-8 文字：

| 開頭 | 內容 |
|---|---|
| `LOG` | 記錄 |
| `PROGRESS <已完成> <總數> <步驟>` | 進度；總數 0 表示無法計數 |
| `MODEL <json>` | 掃描到的模型 |
| `OUTPUT <路徑>` | 寫出的檔案 |
| `ERROR` | 失敗原因；結束碼 1 |
| `DEVICE <代碼> <網址>`、`PAGES <網址>` | 分享時的 GitHub 登入碼、尚未開啟的 Pages 設定頁 |

## 資料夾

設定一律在 `%LOCALAPPDATA%\Polylode\extractor\settings.json`。其他資料依執行方式不同：

| | 從原始碼執行 | 打包版 |
|---|---|---|
| 快取與倉庫 | 專案資料夾的 `assets_cache\` | `%LOCALAPPDATA%\Polylode\assets_cache\` |
| 鳴潮、白銀之城的金鑰檔 | `%LOCALAPPDATA%\Polylode\` | 同左 |

| 位置 | 內容 |
|---|---|
| `extractor\scans\<來源>.json`（設定檔旁） | 上次掃描的清單 |
| `assets_cache\extractor\preview\` | 預覽用的 `.glb` |
| `assets_cache\extractor\endfield_store`、`gf2_store` | 終末地、GF2 的轉換倉庫 |
| `assets_cache\extractor\locks` | 跨行程的寫入鎖 |
| `assets_cache\wuthering_waves`、`silver_palace` | 讀出的遊戲檔與烘焙結果 |

環境變數：

| 變數 | 作用 |
|---|---|
| `ISLANDLIFE_DERIVED_ROOT` | 快取與倉庫的根目錄 |
| `ISLANDLIFE_ENDFIELD_DIR`、`ISLANDLIFE_ENDFIELD_CHARAS_DIR` | 讓打包版讀另一份終末地倉庫。後者指向 `Charas/Endfield`；只設前者會關掉 `Charas` 查找 |
| `ISLANDLIFE_ENDFIELD_NAME_TABLES` | 終末地名稱表的資料夾（`CharacterTable.json`、`I18nTextTable_TC.json`），用來替轉換後的角色資料夾命名 |
| `DOTNET_ROOT` | `build.py` 預設的 .NET 來源，也是從原始碼執行時的 .NET 位置 |

## 既有轉出物

`converted_source` 讀所選資料夾底下三個 `*_Converted/covered_models.json`。

- 清單記的是絕對路徑，程式用資料夾名之後的那一段，對回所選的資料夾。
- 鳴潮套用 `converted.scope.EXCLUDED_WUWA`；`converted/build.py` 也從那裡讀。
- 複製後逐檔比對清單的 `*_sha256`，不同就刪掉複本並報錯。

## 找遊戲安裝與工具

- 每個安裝欄位有一個特徵路徑（`PathSpec.marker`）：

  | 遊戲 | 特徵 |
  |---|---|
  | 終末地 | `Endfield_Data/StreamingAssets/VFS` |
  | GF2 | `GF2_Exilium_Data` |
  | 鳴潮 | `Client/Content/Paks` |
  | 白銀之城 | `SilverPalace/Content/Paks` |

- `sources.require` 從填的資料夾往上（到特徵的層數）或往下三層，找唯一的一份。找到好幾份就報錯，不替使用者挑。
- `locate.steam_installs` 從登錄檔的 Steam 位置與 `steamapps/libraryfolders.vdf` 列出每個遊戲庫，在 `steamapps/common/<遊戲>` 往下找兩層。
- 工具欄位留空時用程式附的（`bundled.py`）：AnimeStudio、Unreal 讀取器、.NET 10。填了卻不存在就報錯，不改用附帶的。

## 檢查

```powershell
.venv\Scripts\python -m pytest tests
.venv\Scripts\python -m ruff check --select F,E9 polylode tests tools build.py main.py
.venv\Scripts\python -m polylode.extractor --selftest selftest.json
```

- `tools/wuwa_cli/CUE4Parse/`（建讀取器時抓下來的）在 `.gitignore` 裡，不會進版本庫，ruff 也會略過它。
- `--selftest` 會匯入全部轉換器、列出來源、核對要隨附的檔案，實際載入預覽的 QML 與一個 `.glb`，並啟動工作行程。報告的 `ok` 是總結果。
- 新增延遲匯入的模組、資料檔或 Qt 外掛時，把它加進 `--selftest` 的檢查清單，再跑一次打包。

只在需要時使用的第三方核對，都裝在自己的資料夾，不進專案：

| 工具 | 核對什麼 |
|---|---|
| Khronos glTF-Validator（npm `gltf-validator`） | `.glb` 是否符合規格 |
| three.js 的 `FBXLoader`（npm `three`，貼圖載入換成空殼） | FBX 能不能被別的讀取器讀 |
| Autodesk FBX SDK 2020.3.11 | 見下 |

`<裝了 fbx wheel 的 Python 3.11> tools/fbx_sdk_check.py <檔.fbx> <場景.json>`（§7.1449）用 Autodesk 的 SDK 讀回 FBX。
SDK 從 Autodesk 的下載頁取得：用 7-Zip 解開 `fbx2020311_fbxpythonsdk_win.exe`，把裡面的 `fbx-2020.3.11-cp311-none-win_amd64.whl` 連同 numpy 裝進自己的虛擬環境。
它印一行 JSON：

| 欄位 | 內容 |
|---|---|
| `imported`、`status` | 讀不讀得進來；另有軸與單位、骨頭的全域靜止偏差與父骨 |
| `parts_bad` | 控制點、多邊形、蒙皮、權重頂點、形態鍵、UV 組、法線任一不同的部件 |
| `bind_mm` | 綁定矩陣的誤差 |
| `placements` | 底色圖的縮放與偏移；另有貼圖數與 SDK 解出的內嵌圖（`<檔>.fbm`） |

## 其他工具

| 腳本 | 用途 |
|---|---|
| `tools/screenshots.py` | 用真實的掃描、預覽與匯出重拍 `Description/Images/` 的截圖；視窗不會出現在桌面上 |
| `tools/intro_video.py` | 用真實的掃描、預覽與匯出錄介紹影片（`Description/Videos/`、`Description/Images/`）、README 的動態圖與播放器的封面；視窗不會出現在桌面上 |
| `tools/guide_markdown.py` | 把網頁教學轉成 GitHub 可以直接閱讀的 `docs/guide.md`、`docs/zh-TW/guide.md`。改完 HTML 就跑一次，`tests/test_guide.py` 會核對。圖片與影片在 `docs/` 之外，若要開 GitHub Pages，來源要選倉庫根目錄 |
| `tools/make_ui_marks.py` | 畫出樣式表用的勾選與箭頭圖（`polylode/extractor/ui/`） |
| `tools/make_icon.py` | 畫出程式圖示 |
| `tools/ef_fbx_blender.py`、`tools/wuwa_source_blender.py` | Blender 執行的腳本：建立 `.blend`、讀回核對 |

## 建置

```powershell
.venv\Scripts\python build.py --dotnet <dotnet 資料夾>
```

| 參數 | 說明 |
|---|---|
| `--dotnet` | 含 .NET 10 執行階段的 dotnet 資料夾，預設 `DOTNET_ROOT` |
| `--wuwa-reader` | Unreal 讀取器，預設 `tools/WuwaReader` |
| `--jobs` | 同時執行的 C 編譯器數，預設 8。記憶體不足時調低 |
| `--check-only` | 不重新編譯，只複製檔案並跑自我檢查 |

步驟：

1. Nuitka 編譯 `main.py`。只收整個 `polylode.extractor`，轉換器靠 import 跟進。已編譯的 C 檔留在 Nuitka 的快取，中斷後再跑會接續。
2. 刪除舊的 `dist\Polylode`，換上新的。
3. 複製 Blender 要讀的 `.py`（`blender_files.REQUIRED`）、AnimeStudio、Unreal 讀取器、.NET 與軟體 OpenGL。Blender 以 `.py` 執行腳本，GF2 匯出也用它們的位元組簽章，所以要原樣複製。
4. 執行打包版的 `--selftest`；失敗就算建置失敗。

有幾個模組刻意不編譯：

| 模組 | 原因 |
|---|---|
| `UnityPy.classes.generated` | 產生 31 MB 的 C 檔，單獨編譯也需要 9 GB 以上。改以 `.py` 放在程式旁，由 `blender_files.load_source_modules` 載入 |
| `scipy.stats` 等、`polylode.game`、`polylode.ui`、`polylode.endfield.seams` | 匯出工具執行時用不到 |
| PyOpenGL 的 Cython 加速模組 | 編譯後會出現 `KeyError: '__reduce_cython__'`；沒有它時 PyOpenGL 用純 Python |

> [!WARNING]
> `silverpalace-keys.json` 在 `build.py` 旁邊時，會以明文放進成品。這樣的成品不要交給別人。
> 其他金鑰檔出現在成品裡會讓建置失敗。

## 發行

| 流程 | 何時 | 做什麼 |
|---|---|---|
| `.github/workflows/ci.yml` | 推送到 `dev`、`main` 與對它們的 PR | lint、測試、原始碼版自我檢查 |
| `.github/workflows/release.yml` | 推送到 `main` | 測試、建讀取器、打包與自我檢查、發佈 `0.1.<執行編號>` |

開發在 `dev`。只把通過 CI 的 `dev` 快轉進 `main`。
