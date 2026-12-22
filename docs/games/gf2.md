# 少女前線 2：追放（GF2）

程式在 `polylode/gf2`，來源是 `extractor/gf2_source.py`。不需要金鑰。

## 掃描與匯出

1. `bundles.scan_directories` 與 `bundles.scan` 建立 bundle 索引。大小與時間沒變的 bundle 不再讀。安裝已經沒有的 bundle 先從索引刪掉，否則改過名的 bundle 會讓目錄指向不存在的檔案（IslandLife §7.1508）。
   平行建索引時，每個工作行程讀完一列就寫進 `bundle_index.worker-<n>.jsonl`；中途停止的話，下次掃描先把這些列併進索引，只補讀剩下的。
2. `batch.declared_entries` 與 `selection.roots_only` 列出候選的根節點，`playable` 篩選。`conversion.json` 記為 `not_model` 或 `excluded_scope` 的不列。
3. 匯出時 `batch.convert_entry` 轉換，`export.export_one` 用 Blender 寫出並讀回；結果是 `ok` 才複製到輸出資料夾。

匯出工具在 `gf2_source.own_scope()` 裡執行：角色表的每個身分都列入（`gender.all_playable`，§7.1455），倉庫是自己的 `assets_cache/extractor/gf2_store`。IslandLife 的轉換仍用它審過的名單。

## 3.0 的網格：`RoleMeshRes`

3.0 的 `_model` 預製物把 `m_Mesh` 留空，由 `RoleMeshRes` 指定網格（IslandLife §7.1510）：`MeshResList` 的每一列有節點底下的路徑（`TransfromPath`，遊戲的拼法）與資源路徑（`MeshResPath`）。`role_mesh.py` 照遊戲的找法掛回，不照名字找：

1. 讀安裝的 Addressables 二進位目錄 `LocalCache/Data/AssetBundles_Windows/catalog_main_<n>.bin`（`addressables.py`）。`n` 是 `GameConfig.cfg` 的 `CacheResVersion` 最後一段。
2. 用路徑算出 key：`BitConverter.ToString(MD5(UTF-16LE(路徑)))`。
3. 位置的 internal id 是資產的 GUID，依賴是一起載入的 bundle。GUID 就是 bundle 的容器 key，型別必須是 `Mesh`。

骨頭、bind pose 與材質照預製物自己的。

| 情況 | 處理 |
|---|---|
| renderer 自己已經有網格（2.x 的預製物也帶 `RoleMeshRes`） | 用自己的，不解析那一列 |
| 目錄的 bundle 沒有那個 GUID | 在整份 bundle 索引找，必須剛好一個 `Mesh`。3.0 的目錄列 60 945 個 bundle，只裝了 8 244 個，網格常在目錄沒列的檔案裡。旁檔的 `catalog_bundles` 是目錄列的檔名，`bundle` 是實際讀的檔 |
| 找不到 key、不是 `Mesh`、bundle 在磁碟上但不在索引、GUID 沒有或不只一個、節點不在 | 報錯 |
| 每個材質槽都是空的（遊戲執行時才給材質，例：海倫 SSR01 的 `flag_*_Effect`） | 不轉，記在 `empty_renderers`（`no material`）。只有部分槽空的照舊報錯 |
| 骨頭清單比網格的 bind 多（Cheeta SR01 的 `cloth_lod0`：117 個骨頭、116 個 bind） | 逐槽核對 `m_BoneNameHashes` 等於骨頭完整路徑的 CRC-32，成立才去掉多出的尾巴（`palette.trim`），記在 `palette_completions`；證不出來就報錯 |

- **篩選**（`playable.has_owned_mesh`）把 `RoleMeshRes` 給的網格算進去，但路徑必須在安裝的目錄裡（`role_mesh.loadable`）。3.0 的兩個影子特效複本 `CeciliaSSR01_slg_shadow` 與 `AgentSSR01_Shadow` 只指向遊戲載不到的路徑，所以記成 `not_model`。沒有目錄的安裝照列。舊的「沒有網格」判定由 `batch.settled` 判為過期並重查。
- **紀錄**：轉換紀錄寫 `role_mesh_res`，renderer 寫 `mesh_source`，`source_files` 含目錄檔，所以目錄換了就會判成來源有變。

## 補骨頭與材質的配方

過場與宿舍的預製物有些 renderer 的骨頭清單或材質槽，和自己的網格對不上。`source_dependencies.json` 的 31 筆配方，用同一角色的衣裝預製物裡**網格位元組完全相同**的 renderer 補回（`dependencies.resolve`，IslandLife §7.686）。

- 每筆的證據：目標與對照網格的位元組相同；目標的 `RoleMeshRes` 只有一列指向那個節點；骨頭完整路徑的 CRC32 逐槽等於 `m_BoneNameHashes`；bind 在預算內。
- 2.x 量的對照來源 `c_…_slg_skin` 在 3.0 換成 `_slg_skin_model`，原本的 21 筆已改指向它。對照節點是網格 SHA-256 等於配方 `mesh_sha256` 的那一個，每筆剛好一個。
- 3.0 新增 10 筆：8 筆是 lod1（Alva `cloth2`／`cloth3`、Loreley 的臉、Ksenia 五件；這些預製物沒有 `LODGroup`，lod1 只是關掉的 renderer，也會轉），2 筆是 Voymastina SSR01 Class 的 `cloth1`（骨頭清單 68／66 槽，網格 73／71 個 bind）。
- 來源物件不在安裝裡時，報「measured on another game version」。

## 哪些部件要顯示

沒有審過的 `display_profiles` 時，`export.scene_document` 依序套用下面的規則。隱藏的部件仍會寫進 FBX 與 `.blend`。

### 1. 遊戲執行時才打開的節點（`presentation.switched_on`）

只打開節點，不打開關掉的 Renderer，因為這些預製物用 `Renderer.enabled` 關 lod1。部件記 `switched_on`，原本的 `source_off` 照記。

| 規則 | 內容 |
|---|---|
| `worn_choice` | 最近的關著節點是預設穿的可替換部件。3.0 的 `_model` 把每個選項的節點都關著（妮基塔 SSR0102 有 84 個，含身體、腿、衣服） |
| `cut_scene_character` | 有 PlayableDirector 的過場預製物（`_Class`、`_Upgrade`、`_Gacha`）裡角色自己的部件。遊戲播放時才把角色填進去；沒有這條規則，過場模型的預覽會是空的 |

`cut_scene_character` 涵蓋三種關法：角色實例節點（`VectorSSR01(Clone)`）、每個部件自己的節點（Biyoca、Voymastina SSR01 Class）、控制軌打開的節點（Lene 的 `LeneSSR01_Mirage`）。

### 2. 細節層級

每個 LOD 家族只顯示最細的一層（`presentation.display_lods`）。

### 3. 可替換部件（`parts.py`）

有些衣裝在同一個預製物裡放了一個部位的好幾種版本（`P1`、`P2`、`P3`），遊戲執行時每個部位挑一種。挑法在 `LocalCache/Data/Table` 的 protobuf 資料表：

| 資料表 | 用途 |
|---|---|
| `ModelConfigData` | 名稱 → 模型編號 |
| `PartsGroupData` | 部位；欄位 5 是衣裝（模型編號 + 1 000 000，36 套都成立） |
| `PartsListData` | 選項；欄位 7 是部位，欄位 2 是第幾個，欄位 4 = 1 是預設穿的（111 個部位都是第 1 個），欄位 5 是解鎖條件 |
| `PartsResourceData` | 選項的節點名（`P1_hip2` 對到 `…_P1_hip2_trans_lod0`） |

- 選項的資源是欄位 3 的編號，可能是 packed 清單（海倫 SSR0102 的上衣，一個選項有 15 個）。表上那一列不一定以選項編號為 key。
- 比對節點名時不看 LOD：選項 `P1_cloth1_Bend` 對到節點 `…_P1_cloth1_lod0_Bend`。
- 少數選項（欄位 8／9，例：庫蕾 SSR0104）不是換節點，不處理。
- 預設以外的選項藏起來，記在 `parts_choice`。

### 4. 同一件衣服的形狀（`presentation.shape_variants`）

`_Bend`、`_Flat`、`_General` 是同一件衣服，頂點數幾乎一樣，只差往前突出多少（海倫 SSR0101 的 `cloth2_lod0`：0.237、0.149、0.197 m）。有 `_General` 時只顯示它，其他記為 `shape`。

### 5. 宿舍版本（`presentation.combat_variants`）

不是宿舍模型時，`_Dorm` 字尾（不分大小寫）的部件藏起來。

- 只認宿舍字尾與模型名：63 個宿舍模型都叫 `…Dorm_…`。戰鬥字尾有 `_Fight`、`_fight`、`_Flight` 幾種拼法，而且戰鬥版和宿舍版不一定在同一個 renderer（春田 SSR0101 的戰鬥高跟鞋在 `cloth2_lod0_Fight`，宿舍涼鞋在 `body_lod0_Dorm`）。
- 根據是遊戲程式的字串常值：`(\w*_lod[0-1](?:_Fight)?)` 與 `ReplaceableModelRes` 裡的 `Fight`；全程式沒有 `_Dorm`。方法本體是加密的，只讀了沒加密的字串表 `#US`，沒有解密程式。

武器材質與 Timeline 的事實由 `scene_facts.py` 讀取，寫進旁檔（[`formats.md`](../formats.md)）。

## 姿勢（`clips.py`、`poses.py`）

### 挑選

取名字屬於這套衣裝、不含 `_slg_`（戰鬥用）的 clip，而且 transform 曲線至少一半落在這套衣裝的節點上。循環的排在前面。bundle 索引列得出每個 `AnimationClip` 但沒有名字，所以 `clip_index.jsonl` 第一次要打開 2 133 個有 clip 的 bundle 補上名字，之後只重讀變動的。

### 讀曲線

- 依 Unity 的三個區塊（streamed、dense、constant）依序編號，binding 依序取用：位置、縮放、尤拉角各 3 條，四元數 4 條。
- **不看 `customType`**：尤拉角的 `customType` 是旋轉順序。當成 1 條曲線，後面每個 binding 都會讀錯，全身縮成一點。
- 最後沒有 binding 的曲線不用（展示動作有 54 條）。

### 蒙皮用的變換

姿勢幀是 Unity 蒙皮用的變換（`clips.skinned`），保留縮放與剪切。少了縮放會看到：

| 模型 | 現象 |
|---|---|
| Clukay SSR01 `CommandCenterBackGround` | `root` 放大 1.202，眼睛跑到臉上方 |
| Clukay 的手腕、腳踝 | 骨頭不等比縮放約 2 倍，差到 75 mm |
| Cheyanne SSR0101 的裙擺 | 三層不等比縮放，末端差 106 mm |

寫檔時 `glb._local_trs` 對著 glTF 實際組出的父骨頭求局部值，並用極分解（`glb._fitted`）取最接近的 TRS。照 Unity 逐骨比對，Clukay 與 Cheyanne 的身體骨頭都是 0.0 mm。

### 去掉只給鏡頭看的動作

過場用的 clip 會在鏡頭看不到的地方把身體拉開。能自由轉動時，看起來就像脫臼。

| 函式 | 處理 | 門檻 |
|---|---|---|
| `clips.strays` | 骨頭離開父骨頭下的原位太遠時，不寫整個 clip。Clukay 的 `Upgrade_*` 把肩胛骨推開 1 m；一般姿勢最多 0.13 m | `poses.TORN` 0.4 m |
| `clips.unsnapped` | 位置在一格內跳開時切段，離原位太遠的段落放回原位並保留轉向。`Love_4` 把 Clukay 的左肩移出 11 cm；一般動作一格最多跳 12 mm | `clips.SNAP` 5 cm |
| `clips.HIDDEN` | 離原位超過這個距離是遊戲把部件藏起來，不算撕裂（Cheyanne 的鞋 217 m、Clukay 的斧頭 100 km） | 10 m |

臀部（根骨頭底下）不列入檢查。

## 眼睛（`eye_bake.py`）

烘焙的理由同[終末地](endfield.md#眼睛eye_bakepy)。

**GF2**（`gf2/eye_bake.py`）：`eye` 程式（pass 0、無 keyword 的變體，UnityPerMaterial 依位元組位移對名）沒有 ramp：
`_MainTex ×（環境光 + 主光 × lerp(_ShadowIntensity, 1, saturate(N·L))）+ _Specularmap × _SpecularIntensity × N·L × 主光`，再乘 `_FinalTint`；
開 `_MAIN_LIGHT_SHADOWS` 的變體 N·L 乘上投影。`eyeblend_add` 是 `貼圖 × _MainColor × _SpecularIntensity × (0.2 + 0.8·N·L·投影)`（只用光的方向、
不乘光色），`eyeblend_multiply` 是 `lerp(1, 貼圖 × _MainColor, _SpecularIntensity)` 不受光。烘焙照舊把疊層與（全亮的）高光貼圖烘進底色，
另把加法層（`EyeLayers_Add`，sRGB，乘 `add_scale`）與乘法層（`EyeLayers_Multiply`，線性）照眼睛自己的 UV 寫成貼圖。`_Specularmap` 預設黑，
2026-11-13 的 168 個 `eye` 材質只有 5 個有。
