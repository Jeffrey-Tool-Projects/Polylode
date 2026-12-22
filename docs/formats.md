# 輸出的檔案

所有來源都組成同一種交換場景（JSON 文件加 NumPy 陣列），由 `polylode/interchange` 寫出。

| 檔案 | 寫出器 | 需要 Blender |
|---|---|---|
| `<名稱>.glb` | `interchange/glb.py` | 否 |
| `<名稱>.fbx` | `interchange/fbx.py`（FBX 7.4 二進位） | 否 |
| `<名稱>.islandlife.json`、`textures/` | `interchange/sidecar.py`，隨每個 FBX | 否 |
| `<名稱>.expressions.json` | 表情裡沒有套用到 `.glb` 的材質控制與曲線 | 否 |
| `<名稱>.blend` | Blender 執行 `tools/` 的腳本 | 是 |
| `<名稱>.shaders/` | `extractor/shader_export.py` | 否 |
| `<名稱>.shaded.blend` | 由 `.shaders/` 建立 | 是 |

## 顯示與隱藏的部件

FBX 與 `.blend` 帶著隱藏的部件（較低的細節層級、可替換部件的其他版本），並設為隱藏；Blender 匯入 FBX 時會照 `Visibility` 0 隱藏。

`.glb` 只寫顯示的部件（`interchange.glb.shown`）。glTF 唯一的隱藏方式 `KHR_node_visibility` 會被 Blender 5.2 與多數檢視器忽略，隱藏的 lod1 與替換造型會全部疊在 lod0 上。放進第二個場景或不放進任何場景也試過，Blender 一樣會匯入。

## 寫完後的核對

| 格式 | 一律做 | 設定 Blender 時 |
|---|---|---|
| `.glb` | — | 以 `tools/ef_fbx_blender.py` 的 `glb` 模式讀回（`readback_problems`） |
| FBX | 讀回檔內骨頭與綁定矩陣，誤差在 0.01 mm／0.01° 內（`endfield/fbxfile.bone_errors`） | 以 `check` 模式匯入再量 |
| `.blend` | 重新開啟，核對網格、骨架，且沒有不在檔內的圖（`blend_problems`） | — |

獨立讀取器的核對方法見 [`tools.md`](tools.md#檢查)。

## 姿勢與表情

姿勢與表情寫成 glTF animation，由設定的「姿勢」「表情」控制；預覽照同樣的設定。

**姿勢**

- 停留的姿勢排在前面，姿勢之間的動作排在後面。
- 每格都用遊戲引擎蒙皮時的變換：動作的世界矩陣乘上靜止世界矩陣的反矩陣，再接到匯出骨頭的靜止框架。只取剛體變換會丟掉縮放，臉會差 8–12 mm。
- 只留線性內插需要的關鍵格（誤差 0.1 mm、0.01° 內，`glb.keys`），所以三十幾個姿勢的模型仍遠低於 100 MB。
- 各遊戲怎麼挑、怎麼解碼姿勢，見各遊戲的文件。

**表情**

- 每個形狀鍵是一個 `expression/<名稱>` 動畫；終末地另有臉部控制、情緒與姿態預設。權重和骨骼共用動作的時間軸。
- GF2 依原始 renderer 路徑與形狀鍵雜湊對應，Unity 的百分比權重除以 100。鳴潮依原始曲線名稱對應，保留 Unreal 的權重與播放速率。
- FBX 與 `.blend` 保留靜態的形狀鍵。
- 已用實際匯出核對：終末地 jsspsi 339 個、GF2 Nikketa SSR0102 24 個、鳴潮 Xin 176 個表情。GF2 與鳴潮的 `.glb` 經 Blender 5.2.2 匯入後，閉眼的權重是 1。

形狀鍵在某個部件上完全不動時（左眉的形狀放在右眉上），也寫一個零值的 sparse accessor。規格允許兩者都省略，但 Qt 的匯入器會因此載不完：終末地 `pelica.glb` 原本永遠停在載入中，補上後 4 秒載完。

## 角色著色資料包

`<名稱>.shaders/` 包含完整的 `.glb`、相對路徑的貼圖、材質對應表 `texture_maps.json`、著色器原始碼與獨立的 Blender 建置腳本。設定 Blender 時，會另外在背景建立並讀回 `<名稱>.shaded.blend`，貼圖與節點都封裝在檔內。原本的 `.blend` 保留眼睛分層等結構。

- 白銀之城預設開啟（`silver_shaders`），其他遊戲預設關閉（`export_shaders`）。
- 沒有設定 Blender 時仍會寫出資料包，資料夾裡的 `README.txt` 有重建命令。
- 預覽不產生資料包。

## FBX 的旁檔 `<名稱>.islandlife.json`

FBX 裝不下的遊戲資料寫在這裡。它是和 IslandLife 之間的介面，改動時要遵守版本規則：

- `schema` 是 `polylode.islandlife-sidecar`，`version` 是 1。移動欄位或改變意義就跳版本；只加欄位不跳。
- 讀的是 FBX 用的同一份交換場景（`sources.write_own` 寫完 FBX 就寫它）。只匯出 FBX 時也會寫。
- 寫不出的值寫 `null` 加原因，不猜。
- 用緊湊 JSON：終末地 EndminF 的 303 個表情佔大半，縮排時 8.5 MB，緊湊時 3.6 MB。

| 段落 | 內容 |
|---|---|
| `model`、`identity` | 檔案、空間；遊戲、角色、安裝版本與來源檔雜湊 |
| `humanoid` | 人形骨表與它的根據 |
| `materials` | 材質原值、著色參數、每張貼圖的位置 |
| `parts` | 每個部件的角色，以及為什麼隱藏 |
| `expressions` | 形狀鍵；終末地的骨頭表情 |
| `physics` | 擺動鏈與碰撞體，格式見 [`sidecar_physics.md`](sidecar_physics.md) |
| `rbf` | 鳴潮的姿勢修正，格式見 [`sidecar_rbf.md`](sidecar_rbf.md) |

### 各段落的細節

- `model`：FBX 檔名、SHA-256、骨架名、空間（Y 朝上、公尺，與 FBX 相同）。
- `identity`（各來源在 `extractor/identity.py`）：遊戲、Polylode ident、角色與衣裝標籤、模型 id、安裝版本、來源檔雜湊、轉換倉庫的 `.npz` 雜湊。
  終末地：預製物 container、模型資產、Avatar；版本是 Steam `appmanifest_*.acf` 的 `buildid`；來源檔是預製物、Avatar 與貼圖所在 bundle 在 VFS 區塊裡
  的那一段（從它的位移到 CAB 對照表同一區塊的下一個 bundle）的 SHA-256——區塊一個最大 1.6 GB，只寫名字不整個雜湊。GF2：bundle 條目、
  角色表列、`GameConfig.cfg` 的 `CacheResVersion`／`CodeResVersion`、Unity 版本、轉換讀過的每個 bundle（`gf2.convert` 的 `source_files`）。
  鳴潮：角色選單的顯示模型 id、各部件的套件、`launcherDownloadConfig.json` 的版本、封存檔戳記、讀取器取出的每個套件檔（`source_provenance.json`）。
  性別與年齡不在這裡，由 IslandLife 從它審過的名單抄入。
- `physics`：擺動鏈與碰撞體（終末地 `BeyondBoneCloth` 與碰撞體元件，`endfield/physics.py`；鳴潮動畫藍圖的 `AnimNode_KawaiiPhysicsGroup` 節點與它引用的 `CurveFloat`，`wuthering_waves/kawaii.py`，讀取結果依安裝快取在主網格資料夾的 `kawaii/`）：每條鏈的根骨、骨頭、塗刷狀態、遊戲參數與碰撞清單，每個碰撞體在參考姿勢放到它的骨頭的 FBX 框架；格式在 `docs/sidecar_physics.md`（IslandLife §7.1512）。沒讀的來源寫 `unread` 加原因。
- `humanoid`：`HumanBodyBones` 名 → 檔內骨名，`status`（`complete`／`partial`／`missing`，以 Unity 的 15 根必要骨為準）、`basis` 與 `source`。
  終末地 `unity_avatar`（`m_HumanBoneIndex` 經 `m_TOS` 對到預製物，`endfield.components.humanoid`；Avatar 沒有手，手指寫缺）。
  鳴潮 `biped_naming_with_parent_chain`（`source_scene.humanoid`：3ds Max Biped 固定的骨名，逐段核對父子）；同時讀主網格的 `USkeleton`
  （讀取器的 `json` 模式，結果快取在部件資料夾的 `skeleton_check.json`）並記下它有沒有 `RigConfig`／`AnimRetargetSources`——
  椿（R2T1ChunMd10011）兩者都沒有，cook 過的骨架不帶人形表。GF2 寫 `missing`：角色預製物的 Avatar 是 Generic（`m_HumanDescription` 沒有骨、
  `m_HumanBoneIndex` 全是 −1），預製物上除了 Animator 沒有別的元件；2026-11-13 掃過安裝裡有 Avatar 的 554 個 bundle，唯一的 Humanoid Avatar
  是 `DefaultMaleAvatar`（骨名就是人形名，不是角色骨架）。
- `materials`：每個部件用到的材質：`native`（遊戲材質的原值：shader、keyword、float、顏色；鳴潮的材質實例）、`style`
  （`character_styles.native_style`，預覽的角色著色用的同一組參數，ramp／surface／LUT 寫屬性名）、`fbx`（FBX 寫進哪個槽：`fbx.write` 回報的
  `report["materials"]`）、`maps`：FBX 內嵌的寫 `in_fbx` 與槽名，其餘複製一份到 `textures/<sha256>.<副檔名>`，記 SHA-256、`srgb`／`linear`、
  縮放與位移；沒有三角形用到的材質只記雜湊不複製。
- `parts`：每個網格、`hidden_by`（`source` 來源就關著；GF2 另有 `lod`、`dormitory`、`alternate`、`shape`、`display_profile`，記在 `gf2.export.scene_document`）、
  每個材質槽的三角形數與角色。角色只看遊戲資料：終末地看 shader（`_Skin` 有 `_SDFLIGHTMAP` 是臉、沒有是身體皮膚；`_Hair`、`_Eye`、
  `_OverlayShadow`、`_VFX`、`HGRP/Effect/…`；`HGRP/CharacterNPR` 是衣物）；鳴潮看材質的 `ShadingModel` 與靜態開關（`MSM_ToonHair` 頭髮、
  `MSM_ToonFace` 有 `UseEyeSDF` 是眼睛、沒有是臉、`MSM_ToonOutline` 外框、`MSM_ToonCommon` 有 `UseSkinMask` 是 `skin_and_clothing`、聲痕參數是特效）；
  GF2 只有眼睛的 shader 分得出（`eye`、`eyeblend_*` 是 `eye_overlay`），`uber`／`ubertrans` 畫皮膚、衣服、頭髮、臉、武器都一樣，寫 `unknown`；
  例外是武器表認得的材質（下面 `weapon`）。每個部件另有 `vertex_colors`（FBX 有沒有寫它的頂點色；寫法在頂層 `vertex_colors`：
  `LayerElementColor` `Col`、ByPolygonVertex、線性 0..1，鳴潮是網格的 8 位元色 ÷ 255，正是 shader 讀到的 `COLOR0`）。
  來源關著的部件多記 `source_off`（`inactive_node` 是最近的關著節點、`renderer_disabled` 是 Renderer 自己關著）；GF2 遊戲會打開的另記 `switched_on`（`by`、`node`），不算隱藏。

### 後來加進 version 1 的欄位

讀第一版的程式讀到的值不變。`weapon` 是新的角色值，不認得它的讀者把它當成用不上的角色，和 `unknown` 一樣。

- 鳴潮卡通材質（`MSM_ToonCommon`、`MSM_ToonFace`、`MSM_ToonHair`）的 `skin_band`（`wuthering_waves/skin_band.py`，見[鳴潮的皮膚帶](games/wuthering_waves.md#皮膚帶skin_bandpy)；臉與頭髮是 2026-11-17 加的，IslandLife §7.1525）：`status`
  （`read` 讀到帶、`table` 係數是幾張圖的查表（ID 圖，見下）、`constant` 係數是常數、`no_skin_color` 這個 shader map 的 base pass 不讀 `SkinColor`（或 shader map 根本沒有 `SkinColor` 參數）、`variants_differ`、`null` 讀不到並寫 `reason`）、
  `source`（`TypeMask` 或頂點色 `COLOR0`）、`channel`、`comparison`／`threshold`（例：`>` 0.9）、`factor_below`／`factor_above`、`uv_set`、
  `table` 的 `inputs`（每個輸入的圖參數名 `map`、`channel`、`uv_set`）、`otherwise`（盒子以外的係數）、`boxes`（每個輸入一段 8 位元值的閉區間、
  該處的 `factor`）、`levels`、`checked_lanes`，
  `constant_factor`、`parameters`（`UseSkinMask`、`UseTypeMask`、`UseSkinMask_DYN`、`DefaultSkinFactor`、`UseFaceAni_SkinMask` 的值與出處）、
  `evidence`（shader map 的 SHA-1、跑過的 base pass 像素 shader、`SkinColor` 在 Material buffer 的槽、沒跑成的變體與原因）。
- GF2 的 `weapon`：材質就是 `GunWeaponData`（欄位 1 武器編號、欄位 9 預製物路徑）某個武器預製物的 Renderer 用的那個材質資產
  （bundle 與 path id 相同，`gf2/scene_facts.weapon_materials`，表在倉庫的 `weapon_materials.json`，依表與 bundle 索引的雜湊重建），
  槽的角色寫 `weapon`。Groza SR0105 的 `Gun_lod*` 用 `cw_KseniaSR01_WL_uber`（武器 10362），Faye SSR01 的 `pistol_lod*` 用
  `cw_FayeSR01_WL_uber`（10432）。用衣裝自己材質的武器（Faye 的 `c_FayeSSR01_slg_weapon_uber`）表上沒有，照舊 `unknown`；
  貼圖不能當證據（武器預製物和其他東西共用遊戲的預設貼圖）。
- GF2 的 `skin_materials`：遊戲資料沒有標本人皮膚——預製物根節點只有 Transform 與 Animator，沒有元件標 Renderer 的種類，
  資料表也沒有；唯一以皮膚命名的浮點 `_IsSkin` 在全部 161 個角色模型的 2 019 個材質裡 315 個是 0、1 704 個沒有（皮膚、臉、衣服都一樣）。
  所以寫 `status` null、原因，並列出這個模型每個材質的 `_IsSkin`。
- GF2 的 `timeline`（2026-11-14 起**每個** GF2 模型都寫，`gf2/scene_facts.apply_timeline`；之前只在有部件被來源關掉時寫）：
  頂層是預製物（根節點與子節點）的每個 PlayableDirector 與它播的 TimelineAsset（`directors`，沒有就是 `[]`）、預製物裡關著的節點
  （`inactive`）；每個部件的 `timeline`（`gf2/scene_facts.path_facts`：路徑上關著的節點、各 director 綁在根與路徑節點上的軌道與片段、
  `activated_by_timeline`）。掃描的 223 個 GF2 模型裡有 director 的 12 個：11 個 `_Class`／`_Upgrade`／`_Gacha` 過場與一個宿舍待機場景，
  戰鬥（`slg`）預製物一個都沒有（IslandLife §7.1503 用它排除過場）。部件是否被來源關掉照舊看 `hidden_by` 的 `source` 與 `source_off`。
  讀不到安裝時頂層寫 `facts_failure`。
- 材質的 `native.source_material`（材質資產的 bundle 與 path id）：同一個材質資產在不同模型裡是同一個值。IslandLife §7.1503 用它認出
  合併低模（`slg_shadow_rig`：一個 renderer 畫另一個模型分在臉、頭髮、身體、衣服幾個 renderer 上的同一批材質資產）；預製物本身
  沒有標它的元件（只有 Transform、Animator、一個 SkinnedMeshRenderer），資料表也沒有引用它。
- 眼睛的 `eye`（IslandLife §7.1491，見各遊戲文件的「眼睛」）：`game`、`status`（`baked`；`null` 加 `reason` 是遊戲的程式在這裡跑不了）、
  `source_base`（未烘的底色圖：FBX 帶的是烘過的）、`maps`（角色 → 材質的貼圖名：`source_base`、終末地 `matcap`、
  GF2 `specular`／`add`／`multiply`、鳴潮 `emission`）、烘了什麼、怎麼看（正面、燈 1）。終末地另有程式的 keyword、
  純量、顏色與 `clipped_texels`；GF2 有 `terms`（程式的式子）、`values`（`_ShadowIntensity`、`_SpecularIntensity`、
  `_FinalTint`）、`layers`、`add_scale`、`multiply_clipped_texels`；鳴潮有 `base_color`（受光）、`emission`（不受光、強度）
  與 `evidence`（跑過的 base pass、各貼圖的 address、靈敏度測試、`HeightLightMap` 各通道的作用）。GF2 的 `eye_layers_baked`
  照舊；`eye` 的眼睛底色在 FBX 裡換成烘過的那一張（`EyeLayers_BaseColor`、`EyeProgram_BaseColor`、`EyeBasePass_BaseColor`）。

### 表情與姿勢修正

- `expressions`：形狀鍵的表情就是 FBX 的 BlendShape（`shape_keys` 列名字與部件）。終末地的臉部控制、情緒與姿態預設是骨頭驅動的
  （它的模型沒有形狀鍵），寫成 `bone_poses`：每個表情動到的骨頭在 FBX 空間的局部變換（3×4，同 FBX 的 `Lcl`）、材質值（表情圖索引）與控制項；
  不烘成形狀鍵，因為形狀鍵是靜止網格上的固定位移，頭一動或兩個表情疊加就和骨頭重複移動。只匯出 FBX 時，終末地也照 `expressions` 設定算這些（不算姿勢）。
- `rbf`（2026-11-16 加進 version 1，IslandLife §7.1514，細節見 [`sidecar_rbf.md`](sidecar_rbf.md)）：鳴潮骨架的 `RBFDriver`（驅動骨、基準骨、targets、驅動的形狀鍵、
  `WeightModifier` 原樣、量到的解法與遊戲的 `RBFPrecomputations` 權重表，表和解法的差寫在 `table.max_error`）與動畫藍圖的 `AnimNode_PoseDriver`
  （來源骨、`FRBFParams`、targets 的旋轉與 `TargetScale`、姿勢資產裡被驅動骨的加法變換），向量與旋轉另寫一份在 FBX 骨頭框架。
  匯出時由 `wuwa_source._rbf` 讀骨架、預算表、動畫藍圖與姿勢資產，快取在部件資料夾的 `rbf/read.json`；終末地與 GF2 寫 `unread`。
