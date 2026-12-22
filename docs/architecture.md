# Polylode 的架構

這份文件說明程式怎麼分工、資料怎麼流動。命令列、資料夾與建置見 [`tools.md`](tools.md)，各遊戲的讀法見 [`games/`](games/)。
文中的 §7.x 是 IslandLife 的逐節紀錄（`docs/updates/`），程式從那裡搬來，證據留在那裡。

## 一次匯出經過什麼

```
遊戲安裝 ─ 讀取 ─→ 轉換倉庫 ─ 組合 ─→ 交換場景 ─ 寫出 ─→ .glb／FBX／.blend
          各遊戲的套件     assets_cache     文件＋陣列       interchange、Blender
```

1. **掃描**：來源列出安裝裡可以匯出的模型。
2. **讀取與轉換**：各遊戲的套件把原始資料解成網格、骨架、材質與動作，存進自己的倉庫，下次重用。
3. **交換場景**：不論哪個遊戲，都組成同一種場景（JSON 文件加 NumPy 陣列）。之後的寫出器不需要知道遊戲。
4. **寫出**：`interchange/glb` 與 `interchange/fbx` 直接寫檔；`.blend` 由 Blender 執行 `tools/` 裡的腳本建立。

## 行程

視窗自己不轉換任何東西。每件重的工作都是同一支程式另開的行程，轉換器出錯時視窗不受影響。

| 工作 | 參數 | 說明 |
|---|---|---|
| 掃描 | `--scan` | 一行一個 `MODEL <json>` |
| 匯出、預覽 | `--run-job` | 印 `LOG`、`PROGRESS`、`OUTPUT`、`ERROR` |
| 3D 檢視 | `--view-host` | 讀模型時會卡住算圖執行緒，所以不放在視窗的行程裡 |
| 平行的部分工作 | `--worker`、`--pose-frames` | 由掃描或匯出行程再分出去 |
| 分享 | `--share`、`--share-github` | 寫網頁並推送 |

- 視窗用 `QProcess` 啟動工作，逐行讀標準輸出；輸出固定為 UTF-8。
- 停止工作時用 `widgets.kill_tree` 連同子行程一起結束。
- 同一個遊戲的共用資料由 `sources.shared_writes(<遊戲>)` 跨行程鎖住，一次只有一個行程寫。鎖由作業系統持有，行程結束就放開。

## 擴充點

`sources.Source` 是加入新遊戲的介面，視窗只認識它：

| 成員 | 內容 |
|---|---|
| `id`、`label` | 識別碼與顯示名稱 |
| `paths` | 使用者要指定的安裝與工具（`PathSpec`）；設定頁照它產生欄位 |
| `scan(settings, log)` | 回傳 `Model` 清單 |
| `export(model, settings, output, formats, log)` | 寫出檔案，回傳路徑 |

`Model` 帶來源、模型編號、角色、衣裝，以及只有該來源看得懂的 `detail`。

## 套件

### `polylode/extractor`：程式本身

| 模組 | 負責 |
|---|---|
| `app.py` | 主視窗、來源頁、匯出佇列與記錄 |
| `settings_page.py`、`settings.py` | 設定頁；設定的讀寫 |
| `preview.py`、`view_host.py`、`preview.qml` | 預覽面板；獨立行程裡的 3D 檢視 |
| `viewer.py` | 模型檢視器頁 |
| `widgets.py`、`theme.py`、`stepbar.py`、`ui/` | 共用元件、樣式表與圖、步驟進度 |
| `scans.py` | 保存每個來源上次掃描的清單 |
| `jobs.py`、`sources.py` | 工作的命令列與執行；來源介面、共用鎖與寫檔 |
| `*_source.py` | 各遊戲的來源；`converted_source` 是既有轉出物 |
| `locate.py`、`bundled.py`、`migrate.py` | 找遊戲安裝；隨程式附的工具；從 IslandLife 搬設定 |
| `identity.py` | 旁檔裡模型的身分與來源檔雜湊 |
| `character_styles.py`、`shader_export.py`、`blender_shader.py` | 角色著色：預覽用的參數、著色資料包、Blender 節點 |
| `share.py`、`github.py`、`web/` | 分享的網頁；GitHub 登入與上傳；網頁自帶的函式庫 |
| `i18n.py`、`i18n.json` | 介面語言；原文是繁體中文 |

細節見 [`app.md`](app.md)。

### 各遊戲

| 套件 | 內容 | 說明 |
|---|---|---|
| `polylode/endfield` | 資產對照表、轉換、姿勢、特效烘焙、擺動鏈 | [`games/endfield.md`](games/endfield.md) |
| `polylode/gf2` | bundle 索引、可玩名單、衣裝的可見部件、姿勢 | [`games/gf2.md`](games/gf2.md) |
| `polylode/wuthering_waves` | 角色表、組合、執行遊戲 shader 的烘焙、姿勢修正 | [`games/wuthering_waves.md`](games/wuthering_waves.md) |
| `polylode/silver_palace` | 封存檔讀取、部件組合 | [`games/silver_palace.md`](games/silver_palace.md) |
| `polylode/converted` | 已轉出模型的範圍與名稱 | — |

鳴潮與白銀之城共用一支 C# 讀取器（[`tools/wuwa_cli`](../tools/wuwa_cli/README.md)，以 CUE4Parse 為底）。終末地用 AnimeStudio 讀。

### 共用

| 套件 | 內容 |
|---|---|
| `polylode/interchange` | `.glb`、FBX 與旁檔的寫出器，不需要 Blender（[`formats.md`](formats.md)） |
| `polylode/mesh`、`polylode/anim` | 網格、骨架、蒙皮、形狀鍵；動作、姿勢 |
| `polylode/core` | 數學、路徑、進度回報 |
| `polylode/gl`、`polylode/chara`、`polylode/origin` | 從 IslandLife 搬來的算圖與角色程式，轉換器用到其中一部分 |

## 原則

- **照遊戲的資料，不猜。** 讀不到的值寫成缺少並附原因；證不出來的對應就報錯，不照名字湊。
- **畫不出來就說。** 沒辦法照遊戲畫的材質設為不可見並記下原因，不寫成灰白表面。
- **寫完就驗。** FBX 一律讀回核對骨頭與綁定矩陣；設定 Blender 時，每個檔案再由 Blender 讀回比對。
- **匯出工具有自己的倉庫。** 終末地與 GF2 寫進 `assets_cache/extractor/` 底下，不碰 IslandLife 遊戲讀的倉庫，也不套用它的角色範圍規則。
- **不隨附遊戲內容。** 轉出的檔案只在使用者的電腦上，除非使用者自己分享；分享時會拒絕程式自己的資料夾。
- **與 IslandLife 不互相 import。** 兩邊都有的轉換器錯誤，兩邊都要修。
