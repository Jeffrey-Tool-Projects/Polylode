# Polylode

[English](../../README.md) · **繁體中文** · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md) · [Français](README.fr.md) · [Deutsch](README.de.md)

**[下載最新版本](https://github.com/Jeffrey-Tool-Projects/Polylode/releases/latest)** ·
**[逐步使用教學](../zh-TW/guide.md)** ·
[從原始碼建置](#從原始碼建置)

## 簡介

Polylode 讀取電腦上已安裝遊戲的角色模型，寫成帶貼圖與骨架的檔案：glTF（`.glb`）、FBX 與 Blender（`.blend`）。它是 Windows 桌面程式：掃描遊戲、用 3D 預覽查看模型、勾選想要的，然後匯出。

[![介紹影片](../../Description/Images/intro_zh_TW.webp)](../../Description/Videos/intro_zh_TW.mp4)

**[▶ 觀看介紹影片](../../Description/Videos/intro_zh_TW.mp4)**：從找到遊戲到匯出完成，大約一分鐘。

| | |
|---|---|
| ![掃描安裝](../../Description/Images/zh_TW/scan.png) | ![模型清單與 3D 預覽](../../Description/Images/zh_TW/preview.png) |
| *掃描安裝* | *模型清單與 3D 預覽* |
| ![一次匯出多個模型](../../Description/Images/zh_TW/export.png) | ![模型檢視器](../../Description/Images/zh_TW/viewer.png) |
| *一次匯出多個模型* | *模型檢視器* |

影片是繁體中文介面，截圖是英文介面。另外也支援簡體中文、日文與韓文。

## 支援的遊戲

| 遊戲 | 可以匯出 | 需要準備 |
|---|---|---|
| 明日方舟：終末地 | 所有可玩角色 | 遊戲安裝 |
| 少女前線 2：追放 | 所有可玩角色的衣裝 | 遊戲安裝 |
| 鳴潮 | 所有可玩角色的展示模型 | 遊戲安裝與 AES 金鑰檔 |
| 白銀之城（Silver Palace） | 所有可玩角色的模型 | 遊戲安裝與 AES 金鑰檔；`.usmap` 映射檔為選填 |
| 既有轉出物 | `*_Converted` 資料夾裡做好的模型 | 那些資料夾；每個檔案核對 SHA-256 後複製 |

Polylode 不含任何遊戲檔案，也不附金鑰。

## 開始使用

需要 64 位元的 Windows 10 或 11。只有 `.blend` 需要 Blender 4.x 或 5.x。

1. **下載**：到 [Releases](https://github.com/Jeffrey-Tool-Projects/Polylode/releases) 下載
   `Polylode-<版本>-windows-x64.zip`，解壓縮到任何地方，執行 `Polylode.exe`。不需要安裝，用到的東西都在資料夾裡。
2. **找到遊戲**：打開「**設定**」，選輸出資料夾，按「**在 Steam 尋找遊戲**」，或自己選安裝資料夾。
3. **掃描**：打開遊戲的頁面，按「**掃描安裝**」。每個遊戲的第一次掃描最久；清單會保留，下次開啟直接列出。
4. **預覽**：選一列，按「**預覽**」。左鍵拖曳旋轉、右鍵平移、滾輪縮放。
5. **匯出**：勾選模型，按「**匯出勾選的模型**」。檔案在 `<輸出資料夾>\<遊戲>\<模型編號>\`。

## 使用說明

### 掃描

| 遊戲 | 第一次掃描 |
|---|---|
| 明日方舟：終末地 | 分批建立安裝的索引，需要幾十分鐘。隨時可以停止，下次會接著做 |
| 少女前線 2 | 建立遊戲檔的索引，需要幾分鐘 |
| 鳴潮 | 從封存檔讀出角色表 |
| 白銀之城 | 開啟加密的封存檔，並檢查每個角色的部件 |

遊戲更新之前，再次掃描會重用這些結果。「**停止掃描**」可以中途停止；新的掃描完成之前，原本的清單都還在。

### AES 金鑰

鳴潮與白銀之城的封存檔有加密，Polylode 需要你這個遊戲版本的金鑰：含有 `mainKey` 與 `dynamicKeys` 的 JSON 檔。第一次掃描、預覽或匯出前，它會在程式旁、`%LOCALAPPDATA%\Polylode`、安裝資料夾與上一層，以及下載、文件和桌面尋找。找不到時會請你選檔案或貼上金鑰。

鳴潮頁面還有兩種方式：「**自動取得 AES 金鑰**」搜尋你自己的遊戲檔（有些版本找不到），「**下載公開 AES 金鑰…**」在你同意後從第三方專案下載。兩種都會先用你的安裝驗證，通過才儲存。

### 預覽

模型的第一次預覽需要轉換，要幾秒到幾分鐘；之後會直接開啟。角色有姿勢或表情時，會各有一個選單，表情會疊在選好的姿勢上。「**著色**」可以在攝影棚燈光與接近遊戲畫面的著色之間切換。「**另存 GLB**」儲存預覽的檔案；更新 Polylode 或遊戲後，用「**重新轉換**」重新產生。

### 匯出

開始匯出時，佇列與記錄會自動打開，並同時轉換幾個模型（「**設定 → 同時匯出**」）。

- 「**停止全部**」與「**重試失敗的**」作用在整個佇列；在一列上按右鍵只處理那一個。
- 失敗的模型會在記錄裡寫出原因，其他模型照常進行。
- 雙擊完成的模型，會在檢視器開啟。

| 按鍵 | 作用 | 按鍵 | 作用 |
|---|---|---|---|
| 空白鍵 | 勾選選取的列 | F5 | 掃描 |
| Enter | 預覽 | Ctrl+J | 顯示或收起佇列與記錄 |
| Ctrl+F | 搜尋 | Ctrl+1 … Ctrl+9 | 切換頁面 |

### 檢視與分享

「**模型檢視器**」列出輸出資料夾裡的模型，也能開啟任何 `.glb`、`.gltf`、`.fbx` 或 `.obj`。可以把檔案拖進視窗任何位置，或把
`Polylode.exe` 設為「開啟檔案」的程式。它有固定視角、線框、深色或淺色背景，並列出 glTF 的內容。

「**分享到 GitHub Pages…**」把 `.glb` 發佈成你自己 GitHub 帳號裡的網頁，任何人都能在瀏覽器裡轉動模型。連結貼到 Discord 會顯示附圖的卡片，網站也能當成 Discord Activity 使用。分享的內容都是公開的，請先確認你可以分享。步驟見[使用教學](../zh-TW/guide.md#share)。

## 檔案內容

| 格式 | 內容 | 適合 |
|---|---|---|
| `.glb` | 遊戲顯示的部件，含骨架、形狀鍵、姿勢、表情與內嵌貼圖 | 網頁檢視器與各種 3D 軟體 |
| FBX | 同一個模型加上隱藏的部件（較低的細節層級、部件的其他版本）、內嵌貼圖與 `.islandlife.json` 資料檔 | Blender、Unity、Maya |
| `.blend` | 和 FBX 相同，材質層保留為真正的圖層 | Blender |

- `.glb` 與 FBX 由 Polylode 自己寫出。設定 Blender 時，每個檔案都會再用 Blender 讀回核對。
- 材質照各遊戲自己的著色器規則處理：裁切、透明、眼睛高光與發光。格式裝不下的效果會烘進貼圖。
- `.islandlife.json` 放 FBX 裝不下的資料：人形骨表、材質原值、擺動鏈與碰撞體。遊戲沒有提供的值會寫成缺少，不會猜測。
- 白銀之城匯出時另有 `.shaders` 資料夾，含貼圖與 Blender 角色著色。其他遊戲可以在設定裡開啟。

## 遇到問題時

| 看到的情況 | 怎麼處理 |
|---|---|
| 掃描、預覽或匯出前要求選檔案 | 缺少必要的檔案。鳴潮與白銀之城要的是 AES 金鑰檔：選檔案或貼上金鑰 |
| 「…」還沒有設定，或「…」不存在 | 到「**設定**」修正那個路徑 |
| 沒有 `.blend` 檔 | 到「**設定**」指定 Blender 執行檔 |
| 遊戲更新了 | 重新掃描；舊的預覽按「**重新轉換**」 |
| 其他問題 | 打開「**佇列與記錄**」，那裡保留工作印出的每一行 |

設定與快取都在 `%LOCALAPPDATA%\Polylode`。

## 從原始碼建置

需要 Windows 與 Python 3.14。要打包程式，還需要 Visual Studio 的 C++ 編譯器與 .NET 10 執行階段。

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m polylode.extractor                # 直接從原始碼執行
.venv\Scripts\python -m pytest tests                      # 測試
.venv\Scripts\python build.py --dotnet <dotnet 資料夾>    # dist\Polylode\Polylode.exe，完成後自我檢查
```

`build.py` 會取代 `dist\Polylode`。打包版還需要 Unreal Engine 讀取器，請先用 [`tools/wuwa_cli`](../../tools/wuwa_cli/README.md) 建出。

> [!WARNING]
> 如果 `silverpalace-keys.json` 在 `build.py` 旁邊，建置會把它以明文放進成品。這樣的成品不要交給任何人。

開發在 `dev` 進行；推送到 `main` 會建置並發佈新版本。

| 文件 | 內容 |
|---|---|
| [docs/architecture.md](../architecture.md) | 程式的組成 |
| [docs/tools.md](../tools.md) | 命令列、資料夾、建置與檢查，以及其他文件的索引 |
| [docs/TODO.md](../TODO.md) | 還沒做完的事 |

## 授權與內容

Polylode 採用 GNU LGPL 2.1（[LICENSE](../../LICENSE)）；附帶的 AnimeStudio 採用 MIT
（[tools/AnimeStudio/LICENSE](../../tools/AnimeStudio/LICENSE)）。它轉換的是你自己電腦上的檔案，除非你自己分享，否則不會離開電腦。請只用在你擁有的遊戲，並遵守遊戲的條款。截圖裡的模型轉自作者自己的安裝。
