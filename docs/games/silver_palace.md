# 白銀之城（Silver Palace）

程式在 `polylode/silver_palace`，來源是 `extractor/silver_palace_source.py`。和鳴潮共用 [`tools/wuwa_cli`](../../tools/wuwa_cli/README.md) 的讀取器（`--game silver_palace`，需要映射檔時加 `--usmap <檔案>`）。Polylode 不附金鑰，也不繞過防作弊或保護機制。

## 需要的檔案

| 設定 | 內容 |
|---|---|
| 安裝資料夾 | 啟動器資料夾，或含 `SilverPalace/Content/Paks` 的遊戲資料夾 |
| `silver_palace_keys` | AES 金鑰 JSON：`mainKey` 與各封包 GUID 對應的 `dynamicKeys`。貼上的金鑰存成 `%LOCALAPPDATA%\Polylode\silver_palace_keys.json` |
| `silver_palace_usmap`（選填） | 封包使用 UE 5.4 未帶版本屬性時的 `.usmap` 映射檔 |
| `silver_palace_scenes`（選填） | 自有的中介場景資料夾，見[下面](#自有的中介場景) |

金鑰的順序：使用者選的檔案，其次是程式旁有效的 `silverpalace-keys.json`，最後是自動搜尋。自動搜尋只讀檔名含 `silver` 的有效 JSON，不會和鳴潮的金鑰混淆。

## 掛載封存檔

- 先檢查 `Content/Paks`、`Saved/Paks`、`Saved/PersistentDownloadDir/Paks` 的 IoStore v7 標頭與公開索引。
- 先以標準 UE 5.4 AES-256-ECB 掛載（v1.0.1.0 Global 等版本），掛不上的再用 CBT2 的 `SilverPalaceAes`（AES／BLAKE3）重試。
- `cue4parse_silver_palace.patch` 處理 1.0 以後標準魔數的 `.pak`、未給金鑰時的掛載，以及略過 `FIoContainerHeader` 尾端自訂的 `SoftPackageReferences`。
- 記錄裡的 `Hero` 與 `Shader` 是封包數，`encrypted` 只計這兩類。各類 `Packages` 是資產套件數（不含重複更新與 BulkData），可能是貼圖、骨架或材質，不能當成人物數。

## 掃描

1. `index` 掛載並回報已解鎖、未解鎖的封包與缺少的 Hero GUID。
2. `extract.hero_models` 把 `ArtRes/CharRes/Hero/<Hero>/<Outfit>/Role/Meshes/Combat/SK_*` 依角色與衣裝分組：
   - 組合 `Body01`、`Face01`、`Hair01`、`Hat01`／`Fur01`；次要髮型 `Hair02` 設為隱藏。
   - `_State01_Body01` 是獨立的變體。
   - 沒有戰鬥目錄時改用 `candidate_packages`。
3. `list-meshes` 驗證每個部件都是 `USkinnedAsset`。

結果格式的版本是 `scan_schema` 2。沒有金鑰也沒有中介場景時，清單是空的。

## 匯出

各部件的 `mesh` 與 `metadata` 有快取。`source_scene.assemble`：

- 合併主體與子骨架部件：支援同一副骨架、leader pose 的子骨架，以及共用骨架再加額外骨頭。
- 把 `/Game/` 與 `/Engine/` 對回 `SilverPalace/Content/` 與 `Engine/Content/`。
- 建材質時優先用 `BaseMap`，過濾 HDR 特效色與粒子貼圖。
- 以嚴格的父子鏈核對，產生 UE5 Mannequin 的 52 骨人形表。

旁檔的 `slot_role` 直接依 `BasePropertyOverrides`（`LocalLightToonType`、`TranslucencyPass`、`ShadingModel`、`BlendMode`）判定 `hair`、`body_skin`、`face`、`eye`、`eye_overlay`、`overlay`、`effect`、`clothing`。

## 材質與著色

### 寫進 `.glb` 的貼圖

- 有明確 `MRA Map` 的材質會建立標準 glTF 貼圖：RGB 依序是環境遮蔽、粗糙度、金屬度，另保留原始 MRA。
- 標為法線的 `NormalMap` 由 DirectX 慣例反轉綠色通道。
- 沒有根據的細節貼圖、背面專用圖與雜訊圖不當作主法線。

著色資料包預設開啟（[`formats.md`](../formats.md#角色著色資料包)）。`texture_maps.json` 記下每個材質的貼圖參數、路徑、色彩空間與摘要，包括標準 glTF 沒有欄位可放的貼圖。

| 格式 | 交付時要一起保留 |
|---|---|
| `.glb` | 內嵌底色與選出的貼圖。原生查表資料 Polylode 讀得到，一般檢視器可能忽略 |
| FBX | `.islandlife.json` 與 `textures/`，否則會缺少其他材質貼圖 |
| Blender | `.shaded.blend` 可以直接開啟；要重建節點需保留整個 `.shaders` 資料夾 |

### 預覽的白銀之城模式

- 來源路徑以 `SilverPalace/Content/` 開頭的材質才套用。以前凡是有 `native_material` 的 Unreal 材質都會被當成鳴潮。
- 讀取 `Shadow Intensity`，`MRA Map` 的 RGB 依序解讀為金屬度、粗糙度、環境遮蔽。
- 舊預覽沒有內嵌 MRA 時，只在本機預覽快取裡核對模型名稱、材質槽、來源摘要與貼圖 SHA-256；對不上就用 glTF 的材質係數。
- Qt 與 Blender 使用同一套自訂光照近似，沒有解譯遊戲的原始著色器。

### 特效平面

有些特效材質沒有底色貼圖（AshleyDefault 背面的兩層火焰、RosyDefault 的兩個特效）。舊的 `.glb` 把推測的白色查表貼圖當成底色，整片顯示成白色。

- 預覽會核對來源、底色的推測方式、佔位圖、透明度來源與特效參數，全部符合才隱藏那個面。一般的白色衣料與有明確底色的材質不受影響，原檔也不變。
- 新的 `.glb` 以透明材質保留這些網格。動態火焰與折射沒有還原。
- 另存舊預覽不會補上舊檔沒有的資料；要更新就按「重新轉換」。

核對方法：用舊快取在攝影棚與白銀之城模式之間切換，背面與側面不該出現白色平面，切回攝影棚時畫面要能還原。測試在 `tests/test_shader_export.py`。

## 自有的中介場景

把 `silver_palace_scenes` 設成根目錄，每款造型放在 `<識別碼>/scene.json`，同一個資料夾放 JSON 指定的 NPZ 與貼圖。格式範例是 `tests/test_interchange_glb.py` 的 `_scene`。掃描會記下所有輸入的 SHA-256，來源變動後要重新掃描。
