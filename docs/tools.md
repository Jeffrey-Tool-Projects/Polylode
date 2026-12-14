# Polylode 的工具與內部說明

（從 IslandLife 的 `docs/tools.md` 搬來，2026-11-02；節號 §7.x 指的是 IslandLife 的逐節紀錄 `docs/updates/`，證據留在那裡。）

## 匯出工具

`python -m polylode.extractor` 開視窗；同一支程式也是 `--scan <來源> <settings.json>`（每個模型印一行 `MODEL <json>`）、
`--run-job <job.json>`（印 `LOG`／`OUTPUT`／`ERROR`，失敗 exit 1）與 `--selftest <報告.json>`（匯入、來源清單與 Blender 要讀的原始檔）。
視窗把每一次掃描與匯出都用 `QProcess` 另起一個自己，轉檔器出錯不會帶走視窗。設定在 `%LOCALAPPDATA%/Polylode/extractor/settings.json`。

- GF2：掃描先 `bundles.scan_directories`＋`bundles.scan`（續跑：大小與 mtime 不變的 bundle 不再讀；安裝已經沒有的 bundle 先從索引刪掉，不然改了名的 bundle 的舊列會讓目錄指向不存在的檔案，IslandLife §7.1508），再 `gf2.batch.declared_entries` → `selection.roots_only`；
  `conversion.json` 記為 `not_model`／`excluded_scope` 的不列。匯出 `gf2.batch.convert_entry` → `gf2.export.export_one`（Blender 寫出與讀回），
  `ok` 才複製 FBX（連同 `textures/`）與 `.blend` 到 `<輸出>/gf2/<編號>/`。轉換暫存仍在 `gf2.store.root()`。
- GF2 3.0 的 `_model` 預製物（IslandLife §7.1510）：SkinnedMeshRenderer 的 `m_Mesh` 全是空的，網格由預製物裡的 `RoleMeshRes`（`MeshResList`：`TransfromPath` 是它所在節點底下的路徑、`MeshResPath` 是資源路徑）指定。
  `gf2.role_mesh` 照遊戲的找法掛回：`gf2.addressables` 讀安裝的 Addressables 二進位目錄 `LocalCache/Data/AssetBundles_Windows/catalog_main_<n>.bin`（*n* 是 `GameConfig.cfg` 的 `CacheResVersion` 最後一段），
  key 是 `BitConverter.ToString(MD5(UTF-16LE(路徑)))`，位置的 internal id 是資產的 GUID、依賴是一起載入的 bundle；GUID 就是那個 bundle 的容器 key，類型必須是 `Mesh`。
  骨頭、bind pose、材質照預製物自己的。renderer 自己已經有網格的（2.x 的預製物也帶 `RoleMeshRes`，例 Mosinnagant SSR01 Class，路徑在 3.0 的目錄裡可能已經沒有）照用自己的，那一列不解析，目錄也不開。
  目錄列的 bundle 安裝裡常常沒有（3.0 的目錄 60 945 個，裝了 8 244 個），網格卻以同一個 GUID 在安裝裡另一個目錄沒列的 bundle 檔（`_model` 預製物本身也在這種檔裡）：目錄的 bundle 都不裝著那個 GUID 時，改在整份 bundle 索引找 GUID，必須剛好一個 `Mesh`；旁記 `catalog_bundles` 是目錄列的檔名、`bundle` 是實際讀的檔。
  找不到 key、不是 `Mesh`、目錄的 bundle 在磁碟上但不在索引（要重掃）、整份索引沒有或不只一個那個 GUID 的 `Mesh`、節點不在，都報錯，不照名字找。
  每個材質槽都是空的 renderer（配方補完之後）照預製物出貨畫不出來，遊戲執行時才給材質（海倫 SSR01 的 `flag_*_Effect`，網格只由 `RoleMeshRes` 指定；之前它們是沒有網格的 renderer），跟沒有網格的一樣不轉、記在 `empty_renderers`（`reason` `no material`）；只有部分槽空的照舊報錯。
  骨頭清單比網格的 bind 多時（舊版預製物配 3.0 目錄的網格：Cheeta SR01 的 `cloth_lod0` 117 個骨頭、網格 116 個 bind），只有網格的 `m_BoneNameHashes` 逐槽等於清單前段骨頭完整路徑的 CRC-32、bind 也在預算內，才把多出來的尾巴去掉（`palette.trim`；Unity 只用 bind 數以內的索引蒙皮），記在 `palette_completions`；證不出來照舊報錯。
  掃描的篩選（`playable.has_owned_mesh`）把 `RoleMeshRes` 給的網格也算進去，但路徑必須在安裝的目錄裡（`role_mesh.loadable`；遊戲載不到目錄沒有的路徑，3.0 的兩個影子特效複本 `CeciliaSSR01_slg_shadow`、`AgentSSR01_Shadow` 的 `_model` 只指這種路徑，因此記成 `not_model` 不列；沒有目錄的安裝照列，`SCREEN` 5）；之前的「沒有網格」判定由 `batch.settled` 判成過期、重查。轉換紀錄寫 `role_mesh_res`、renderer 宣告寫 `mesh_source`，
  `source_files` 多一列目錄檔（目錄換了，`polylode_roster sources` 就會把模型判成來源有變）。
- GF2 的來源相依配方（`gf2/source_dependencies.json`，IslandLife §7.686；`gf2.dependencies.resolve`）：過場與宿舍的預製物（Alva、Cheyanne SSR01 Upgrade，KseniaDorm Cloth Idle，Loreley、Mosinnagant、Vector、Voymastina SSR01 Class）有些 renderer 的骨頭清單或材質槽與自己的網格對不上，照本人衣裝預製物裡網格位元組完全相同的那個 renderer 補回。2.x 量的對照來源 `c_…_slg_skin` 在 3.0 不在了，同一個 CAB 換成 `_slg_skin_model`：原本 21 筆配方的來源改指它（對照節點是 `RoleMeshRes` 給的網格 SHA256 等於配方 `mesh_sha256` 的那一個，每筆剛好一個），來源預製物照 `role_mesh.assignments` 掛網格再讀。3.0 另外新量 10 筆：8 筆 lod1（Alva cloth2／cloth3、Loreley face、Ksenia 五件；這些預製物沒有 `LODGroup`，lod1 只是關掉的 renderer，也會轉），2 筆 Voymastina SSR01 Class 的 cloth1 lod0／lod1（骨頭清單 68／66 槽、網格 73／71 個 bind，沒有上層 Avatar 可補；對照在 `c_VoymastinaSSR01_slg_skin_model`），共 31 筆；證據照原本的：目標網格與對照網格位元組相同、目標的 `RoleMeshRes` 只有一列指那個節點、骨頭完整路徑的 CRC32 逐槽等於 `m_BoneNameHashes`、bind 在既有預算內。來源物件不在安裝裡時報「measured on another game version」。
- GF2 的可見性（沒有審過的 `display_profiles` 時，`gf2.export.scene_document`）：先把遊戲執行時才打開的節點當成開著（下面），再取幾條規則的聯集，被藏的照樣寫進 FBX 與 `.blend`、只是隱藏（Blender 匯入 FBX 時會照 `Visibility` 0 隱藏）。`.glb` 只寫顯示的部件（`interchange.glb.shown`，三個來源都一樣）：glTF 唯一的隱藏方式 `KHR_node_visibility` 在 Blender 5.2 與多數檢視器被忽略，隱藏的 lod1、替換造型會全部疊在 lod0 上；放進第二個場景或不放進任何場景也實測過，Blender 一樣會匯入。
  - 遊戲打開的節點（`presentation.switched_on`，部件記 `switched_on`，`source_off` 照記）：只開節點，不開關掉的 Renderer（這些預製物用 `Renderer.enabled` 關 lod1）。
    `worn_choice`：最近的關著節點是預設穿的可替換部件——3.0 的 `_model` 把每個選項的節點都關著出貨（妮基塔 SSR0102 84 個，身體、腿、衣服都在內），2.x 是開著的。
    `cut_scene_character`：有 PlayableDirector 的過場預製物（`_Class`／`_Upgrade`／`_Gacha`）裡角色自己的部件，遊戲播放時會把角色填進去，預製物用哪種方式關著都一樣：
    角色實例節點（`VectorSSR01(Clone)`、Loreley 巢狀的 `c_LoreleySSR01_Class (1)`）、每個部件自己的節點（Biyoca、Voymastina SSR01 Class，角色 clip 沒有任何 `m_IsActive` 綁定）、
    控制軌打開的節點（Lene 的 `LeneSSR01_Mirage`）。沒有這條規則時這些過場模型的預覽是空的。
  - LOD：每個 LOD 家族只顯示最細的一層（`presentation.display_lods`），在上一條之後算。
  - 可替換部件（`gf2/parts.py`）：有些衣裝在同一個 prefab 裡放了一個部位的好幾種版本（妮基塔 SSR0102 的上衣、裙子、腿各有
    `P1`／`P2`／`P3`，renderer 全都 active），遊戲執行時每個部位挑一種。挑法是安裝裡 `LocalCache/Data/Table` 的資料表（protobuf，
    `rows` 不靠 schema 解）：`ModelConfigData` 名稱 → 模型編號；`PartsGroupData` 的部位（欄位 5 是衣裝 = 模型編號 + 1 000 000，表上 36 套都成立）；
    `PartsListData` 的選項（欄位 7 部位、欄位 2 是 P 幾；欄位 4 = 1 是不用解鎖、預設穿的那一個，其他帶欄位 5 的解鎖條件，111 個部位都是 index 1）；
    `PartsResourceData` 是選項的節點名（`P1_hip2` 對到 `…_P1_hip2_trans_lod0`）。預設以外的選項的節點藏起來；記在文件的 `parts_choice`。
    選項的資源是欄位 3 的 `PartsResourceData` 編號（一個，或 packed 清單：海倫 SSR0102 的上衣一個選項 15 個），表上那一列不一定以選項編號為 key；
    節點名比對時不看 LOD（選項 `P1_cloth1_Bend` 是節點 `…_P1_cloth1_lod0_Bend`）。
    少數選項（欄位 8／9，例：庫蕾 SSR0104）的資源不在 `PartsResourceData`，不是換節點，這裡不動它們。
  - 同一件衣服的形狀（`presentation.shape_variants`）：`_Bend`／`_Flat`／`_General` 是同一件衣服蓋同一塊、頂點數幾乎一樣，只差往前突出多少
    （海倫 SSR0101 `cloth2_lod0`：5 521／5 525／5 589 個頂點，往前 0.237／0.149／0.197 m）；遊戲挑一種（程式字串裡沒有這些字）。有 `_General` 時只顯示它，
    其他記 `shape`。SSR0101 的預製物三種都開著出貨，之前三件疊在一起畫。
  - 宿舍版本：不是宿舍模型的模型，`_Dorm` 字尾（不分大小寫）的部件藏起來（`presentation.combat_variants`）。`slg` prefab 是戰鬥模型；
    依據是遊戲程式的字串常值：戰鬥合併旁的 `(\w*_lod[0-1](?:_Fight)?)`、可替換部件程式（`ReplaceableModelRes`）裡的 `Fight`，全程式沒有 `_Dorm`。
    戰鬥版和宿舍版不一定在同一個 renderer（春田 SSR0101 的戰鬥高跟鞋在 `cloth2_lod0_Fight`、宿舍涼鞋在 `body_lod0_Dorm`），戰鬥字尾也有
    `_fight`（昭輝、Vepley、Cheeta）與 `_Flight`（Nagant SR0101）的拼法，所以只認宿舍字尾與模型名：63 個宿舍模型都叫 `…Dorm_…`，
    其中唯一帶 `_Dorm` 部件的（Phaetusa）只有宿舍版。
    遊戲程式（HybridCLR 的 `Assembly-CSharp.dll.bytes`）的方法本體是加密的，只讀了沒加密的字串常值表 `#US`，沒有解密程式。
- 鳴潮、GF2 全部可玩角色（§7.1455）：`wuthering_waves.scope.read_scope` 讀每個 `RoleType` 1、非試用的角色（網格在 `/Game/Aki/Character/Role/` 下）；GF2 的匯出在 `gf2_source.own_scope()` 裡跑：`gf2.gender.all_playable()`（角色表的每個身分都通過，選取記 `all_playable`，只有這個模式裡算數）＋工具自己的 GF2 倉庫（`ISLANDLIFE_GF2_DIR` → `assets_cache/extractor/gf2_store`）。遊戲自己的轉換仍是已核實女性。
- 模型檢視器（§7.1455，`extractor/viewer.py`）：同一個 `preview.qml`（多了 `wireframe`、`backdrop`、`light` 與 `look(yaw, pitch)`），列出輸出資料夾的 `.glb`／`.gltf`／`.fbx`／`.obj`，可開啟或拖進檔案；`ModelExtractor.exe <檔案>` 直接開在這頁。glTF 的內容由 `model_info` 讀它自己的 JSON（頂點按 POSITION 陣列只算一次）。
- 分享到 GitHub Pages（`extractor/share.py`，`--share <模型.glb> <網站資料夾>`）：Discord 不顯示 3D 模型，連結只顯示 Open Graph 卡片，所以模型寫成網站上的 `models/<名稱>/`（`model.glb` 先經 `shown_copy` 拿掉隱藏部件、`card.png` 1200×630 由 `preview.snapshot` 照預覽離屏畫出、`index.html` 用固定版本的 `model-viewer`），首頁列出所有分享的模型。網址由 origin 推得（`https://<帳號>.github.io/<倉庫>/`）；只 `git commit -- <那些路徑>`，使用者自己暫存的東西不會被帶進去；單檔超過 GitHub 的 100 MB 上限就拒絕。檢視器選好幾個 .glb（Ctrl／Shift）一起分享：一個工作把它們都寫好、檔案 4 個一起上傳（`github.UPLOADS`），成一個 commit（`publish_many`，訊息 `Share a, b and N more`），清單只更新一次；分享進行中也可以再開新的分享，同一個網站的「讀清單→寫→commit」由 `shared_writes("github-site")`／`("pages-site")` 一次一個（兩個同時跑時，後寫的會把前一個的模型從清單蓋掉）。卡片圖從去掉動畫的姿勢複本畫（`posed(still=True)`：第一個姿勢已經寫進節點，動畫只會讓 Qt 多建幾十萬個物件），一個模型的卡片畫不出來（60 秒內載不完）就改用只有名稱的卡片（`plain_card`）並記錄，不讓整批分享失敗。形狀鍵：在某個部件上完全不動的形狀（左眉的形狀放在右眉上）也寫一個零值的 sparse（`glb._Builder.sparse`）：沒有 bufferView 也沒有 sparse 的 accessor 照規格是全零，但 Qt 的匯入器載不完（終末地 pelica.glb 永遠停在載入中；補上後 4 秒載完）。倉庫裡被刪掉的模型（`models/<名稱>/model.glb` 不在了）不再列入：API 分享用 `git/trees/<分支>?recursive=1` 對過 `models.json`（GitHub 回應被截斷時不刪），本機複本只算有 `model.glb` 的資料夾；首頁的 `site.js` 在卡片圖載不到、而且模型檔回 404 時把那張卡片拿掉，下次分享前也不會留著壞掉的項目。
- 用 GitHub 帳號分享（`extractor/github.py`，`--share-github <模型.glb>`）：網站資料夾留空時走這條。輸出行多了 `DEVICE <代碼> <網址>`（視窗複製代碼、開瀏覽器、顯示可取消的對話框）與 `PAGES <設定頁>`（Pages 還沒開時）。授權檔 `extractor/github_token.bin`（DPAPI）與 `github_account.json`（只有帳號名）在使用者資料夾；token 不會印出。測試用 `tests/test_github_share.py` 的假 GitHub。
- Discord Activity（`share.SITE_SCRIPT`，設定 `discord_activity`）：Discord 載入 Activity 是透過自己的代理（`<app id>.discordsays.com`，URL 對應的根 `/` 指到分享網站），而且只能連到那個網站，所以 3D 檢視器與 Discord Embedded App SDK（`extractor/web/`，固定版本、附授權）都由網站自己提供，模型頁也不再用 CDN。首頁帶 `?frame_id=` 開啟時就是 Activity：非同步做 SDK 的 `ready()`，點模型在同一頁開啟（換頁會丟掉 SDK 讀的 `frame_id`）；在一般瀏覽器裡卡片仍是連到各模型頁的連結。SDK 檔名用 `.js`：本機測試伺服器把 `.mjs` 回成 `text/plain`，模組腳本就被拒絕。`--selftest` 檢查這些檔案有沒有帶進打包版。
- 姿勢（`endfield/poses.py`，設定 `poses`，預覽照同一個設定）：角色自己 `animations/ui/` 底下、clip 自己 `m_LoopTime` 為真的 clip（endminm 24 個裡 10 個）；第一次用 `Pipeline.convert_clips` 從安裝解碼進倉庫（約 15 秒）。每格在角色自己的骨架上評估，經 `rigscene.skinned` 成為匯出骨頭的座標框：runtime 蒙皮用的變換（評估出的世界矩陣乘上靜止世界矩陣的反矩陣，接到 `bone_rest`，靜止時差 0）。只取 `rest_matrix` 會丟掉 clip 的縮放：jsspsi 的嘴唇縮到 0.35、瞳孔 0.16、眼睛高光 0.27，endminf 的牙齒 0.32、舌頭 0.41，臉差 8–12 mm；改用 `skinned` 後逐格比對 0.00 mm。存成 `arrays["anim<k>"]`；`interchange/glb` 把骨頭改寫成 translation／rotation 節點並寫成 glTF animation，只寫離開靜止的頻道。分享的網頁用 `model-viewer` 的 `availableAnimations` 列出姿勢，卡片圖由 `share.posed`（第一個姿勢的第一格寫進關節）畫出。
- 少女前線 2 的姿勢（`gf2/clips.py`、`gf2/poses.py`）：服裝自己名字的、不含 `_slg_`（戰鬥用）的 clip，`m_LoopTime` 為真、transform 曲線至少一半落在這套服裝的節點上（Nikketa SSR0102：8 個待機）。bundle 索引本來就列出每個 `AnimationClip`（沒有名字），`clip_index.jsonl` 只打開有 clip 的 2133 個 bundle 補上名字，之後只重讀有變動的。曲線照 Unity 的三個區塊（streamed 每個 key 存它那一段的三次式、dense、constant）依序編號，binding 依序取用：Transform 的位置／縮放／尤拉角 3 條、四元數 4 條，**不論 customType**（尤拉角的 customType 是旋轉順序；當成 1 條會讓後面每個 binding 都讀錯，全身縮成一點），最後沒有 binding 的曲線（展示動作有 54 條）不用。姿勢幀照存檔節點的同一條路做出（`to_project(local_matrix)`、根在原點、`rest_matrix`），不動的節點重建誤差 2e-8。`rest_matrix` 拿掉縮放，所以姿勢幀不是 clip 世界矩陣的 `rest_matrix`，而是 Unity 蒙皮用的變換（`clips.skinned`：世界矩陣乘上靜止世界矩陣的反矩陣，再接到場景的剛體靜止幀），縮放、剪切都在；glTF 寫成 `scale` 頻道。少了它，縮放過的骨頭底下每根骨頭都離父骨頭遠了那個倍數、皮卻是靜止的大小：Clukay SSR01 的 CommandCenterBackGround 把 `root` 放大 1.202，眼睛（自己的骨頭）跑到臉上方；`hand_*_Ctrl2_Jnt_skin`／`foot_*_Ctrl4_Jnt_skin` 被不等比縮放到約 2 倍，手腕、腳踝差到 75 mm；Cheyanne SSR0101 的裙擺三層不等比縮放，末端差 106 mm。寫檔時 `glb._local_trs` 對著 glTF 實際組出的父骨頭求每根骨頭的局部值，並用 `glb._fitted`（3×3 的極分解：最近的旋轉、沿它的軸的縮放）取最接近的 TRS；Unity 的變換階層本來就是一層層 TRS，所以這樣組回來跟 Unity 一樣。照 Unity 蒙皮（`world_frame @ inverse(world_rest)`）逐骨比對，Clukay、Cheyanne 的身體骨頭都是 0.0 mm。過場用的 clip 會在鏡頭看不到的地方把身體拉開（`Upgrade_*` 在臉部特寫時把 Clukay 兩邊肩胛骨推開 1 m、Cheyanne 的頸 0.46 m；Clukay 的 `Class_*` 0.54 m），自由轉動看就像身體撕裂：`clips.strays` 量骨架骨頭（名字 `_L`／`_M`／`_R` 結尾、父骨頭也是，根底下的臀部不算）離開父骨頭下原位的最大距離，超過 `poses.TORN`（0.4 m）就不寫；一般姿勢最多 0.13 m。離原位超過 10 m（`clips.HIDDEN`）的那一格是遊戲把部件送走藏起來（Cheyanne 臥室裡的鞋 217 m、Clukay 上課時的斧頭 100 km），不算撕裂。有些 clip 用 stepped key 在鏡頭用的那幾秒把骨頭瞬間移走再移回（Love_4 在 2.4–6.07 秒把 Clukay 的左肩移出肩胛骨 11 cm，Upgrade_* 的肩胛骨 1 m，Class_* 分兩步 0.33／0.54 m），自由轉動看就是手脫臼：`clips.unsnapped` 把骨架下骨頭的位置曲線在一格跳超過 5 cm（`clips.SNAP`）的地方切開，中位數離原位超過 5 cm 的段落放回原位（轉向保留），臀部（根骨頭底下）與超過 10 m 的隱藏不動。Clukay 一般動作一格最多跳 12 mm。
- 鳴潮的姿勢（`wuthering_waves/poses.py`）：角色資料夾的 `CommonAnim/UiAnim`，只取在模型自己骨架上、非 additive、**結尾回到起點**的 clip（UE 的 AnimSequence 沒有循環旗標；Xin 的 `_Loop` 與 `Team_Stand` 首尾差 ≤ 0.02 cm／1.7°，`_Start`／`_End` 差 86～309 cm，門檻 0.5 cm／2°）。遊戲用 ACL 壓縮，CUE4Parse 要 CMake 建的原生庫才解得開，所以讀取器的 `anim` 模式把序列化的骨頭資料原樣寫出（`<k>.acl`，patch 讓 `UAnimSequence` 保留它），連同 track→骨頭對照與參考姿勢，用 AnimeStudio 帶的 `acldb_zzz.dll`（終末地同一個）解碼：標頭 `0xAC11AC11`，每個 track 是 UE 空間的旋轉／位移／縮放。幀照 case 的靜止姿勢同一條路做出（鏡像、公分→公尺、組合），再把 UE 蒙皮用的變換（世界矩陣乘上原生靜止世界矩陣的反矩陣）接到 `bone_rest`（`rigscene.carried`），縮放都在，不動時差 6e-8。之前照 `bake_uniform` 逐幀去縮放：Xin 的武器在 `Ui_Chip_End`、`Ui_Resonant_Start` 被縮到 0 藏起來、`Ui_Weapon_*` 縮到 0.2，匯出卻是原大小（差 30 mm）；縮到 0 的軸畫成 `rigscene.LEAST_SCALE` 長，轉向照 clip（`rigscene.least`）。Xin 的 15 個 clip 逐骨比對 0.0 mm。不是 ACL 緩衝的序列由讀取器自己用 CUE4Parse 解成 `<k>.bin`：`<k>.json` 也寫參考姿勢（`reference`）、每根骨的軌有沒有 key（`keyed`）與旋轉／位移／縮放各有沒有 key（`components`）；additive 的序列寫存著的差（轉換時先把 `AdditiveAnimType` 清掉，CUE4Parse 才不會把它疊到基準姿勢上、每根骨都填滿），沒有 key 的分量是 additive 的單位元（旋轉單位、位移 0、縮放 0，引擎照 `base × (1 + s)` 疊），另記 `additive_type`、`base_pose`（IslandLife §7.1789：Fuluoluo Md1 的 `Rib_Stand1` 以前讀成疊好的整個姿勢，差量與哪幾根骨有 key 都讀不出）。
- 表情導出沿用 `poses` 設定，寫入 GLB。少前 2 按原始 renderer 路徑與形狀鍵 hash 綁定，Unity 百分比權重除以 100；鳴潮按原始曲線名稱綁定，保留 Unreal 權重與播放速率。表情權重和骨骼共用動作時間軸。
- 原始形狀鍵另列為 `expression/<名稱>` 動畫。終末地以角色自己的臉部與耳朵配置評估控制項、情緒及姿態預設。材質控制與未對應曲線保留在旁邊的 `<模型>.expressions.json`，不當成已經套用到 GLB。FBX 與 `.blend` 沿用原有靜態形狀鍵功能。
- 終末地資產索引包含 `MonoBehaviour`。索引完成記錄和每批收據都比對物件類型清單；舊索引會重建，避免表情配置永久查不到。
- 實際匯出已驗證終末地 jsspsi 的 339 個表情／臉部控制動畫、少前 2 Nikketa SSR0102 的 24 個表情控制、鳴潮 Xin 的 176 個控制。少前 2 與鳴潮的 GLB 經 Blender 5.2.2 匯入後閉眼控制權重為 1。內建預覽直接讀取 GLB 的完整權重時間軸，補齊 Qt 匯入器省略的後段形狀鍵，切換動畫時恢復預設權重。
- 匯出佇列與速度（`extractor/app.py`、`sources.shared_writes`）：佇列照設定「同時匯出」（1–4，預設 2）同時跑幾個匯出行程。各遊戲共用的轉換資料（GF2 的倉庫與 results 檔、clip 索引；終末地的倉庫轉換、clip 解碼、shader；鳴潮的設定表、部件網格、材質、shader 快取與檔案索引）由 `shared_writes(<遊戲>)` 跨行程鎖住，一次一個寫（預覽和匯出同時跑時也一樣），之後的組合、姿勢、寫檔各自平行。姿勢原本逐骨逐格算（Clukay SSR01 一個模型 210 萬次小 SVD，約 4 分鐘）：改成一根骨頭的所有格一次算（`rigscene.skinned`／`carried` 收整段、靜止幀只算一次；GF2 `clips._locals`、鳴潮 `_native_locals`），終末地另把只有一個 key 的曲線放到同一個時間格（`poses.one_grid`）走批次取樣，並把各 clip 分給最多 6 個工作行程（`--pose-frames`，`endfield_source.frames_in_workers`，失敗的那組改在本行程算）。一個 clip 只解碼一次（`clips.DECODED`）。結果與舊算法逐格相同（差 ≤ 7e-6）：Clukay 整個匯出約 5 分鐘 → 55 秒，jsspsi 25 個姿勢 167 秒 → 20 秒。`--selftest` 會啟動一個空的姿勢工作行程（`pose_worker`）。掃描也拿同一把遊戲鎖（`jobs.run_scan`），跟同遊戲的匯出、預覽不會同時寫共用索引。GF2 的掃描每次都把 8,059 個 bundle 的目錄重讀一遍、逐位元組解遮罩：`bundles.scan_directories` 改成大小與時間沒變的檔案沿用舊列、解遮罩用 numpy（`_unmasked`），熱掃描 87 秒 → 8 秒，8,059 列逐列相同。第一次掃描或遊戲更新後的冷掃描，bundle 索引（`bundles.index_row`）與根節點檢查（`batch.checked_groups`）分給工作行程（`--worker gf2-index`／`gf2-roots`，`jobs.in_workers`，切成連續的段、照順序接回，失敗的段改在本行程做）；工作行程啟動約 3–4 秒，所以超過 100 個 bundle（索引）／150 個（根節點）才分。200 個 bundle 的索引：本行程 10.6 秒、6 個行程 6.0 秒，結果相同。`--selftest` 也會啟動一個 `--worker echo`（`worker`）。
- 預覽（§7.1455，`extractor/preview.py`、`preview.qml`）：選一列按「預覽」，用匯出的同一個子行程只寫 `.glb`、不經 Blender，到 `assets_cache/extractor/preview/<來源>/<模型>/`；Qt Quick 3D 的 `RuntimeLoader` 讀它、照邊界取景，`OrbitCameraController` 轉動。光源：前上方主光、背光、下方補光，加上正上方一盞（`preview.qml` 的 `topLight`，預設 0.6，跟著「光」的倍率）；角色著色器（`character.frag`）用自己固定的光向、不讀場景光，所以同一盞上方光也加在它的最後一步（朝上的面依 `N.y` 加亮）。打包帶 `--include-qt-plugins=qml`，`--selftest` 的 `preview_qml_errors` 實際載入一次。
  - 姿勢：`RuntimeLoader` 把每個 glTF animation 做成一個 `Timeline`＋循環的 `TimelineAnimation`（以動畫命名，只有第一個啟用）。載入完成後 `view_host.Poses` 找出它們（略過關鍵格：GF2 Clukay 31 個姿勢有 57 萬個 `Keyframe`，全部找一遍要 12.7 秒），回報 `POSES [...]`，預覽面板與檢視器列成下拉選單；換姿勢時先停用其他 timeline（停用會把它動過的骨頭放回原處，檔案裡沒寫的靜止頻道才回得去）再啟用選的那個。`--selftest` 載入帶兩個動畫的三角形，確認找得到兩個姿勢。表情（名為 `expression/…` 的動畫：GF2／鳴潮每個 morph target 一個、終末地的臉部控制與預設）跟姿勢分開：設定有自己的「表情」勾選（`Settings.expressions`，三個遊戲的 `add(..., expressions=)`），檢視行程另外回報 `EXPRESSIONS [...]`，面板多一個「表情」選單（第一項「無」），選的表情疊在姿勢上播（`Poses.express`：在姿勢之後啟動，每格後套用，臉部權重與骨頭以表情為準）。分享的網頁（模型頁與 Discord 活動）也分成兩個選單：附帶的 `model-viewer` 升到 4.1.0（第一個有 `appendAnimation` 的版本），姿勢當主動畫，選的表情疊上去（權重 10，臉部跟姿勢重疊的軌以表情為準），身體不再回到 A pose；換姿勢後再疊一次。Discord 活動的上方列另有「Light」滑桿（0.2–3，調 `exposure`），換模型時保留。姿勢可能把角色放到別處（GF2 的 CommandCenterBackGround 把 Clukay SSR01 放在旁邊 2.4 m、1.2 倍大），所以每換一個姿勢，`Poses` 量骨架（姿勢會動的節點與其下的節點，網格節點不算）的位置，把檔案的靜止範圍跟著移過去、保留它超出骨架的邊距，再從目前的角度重新取景（`preview.qml` 的 `refit`）；離骨架中央超過靜止骨架 3 倍遠的節點（遊戲把部件送走藏起來，Cheyanne 的鞋 217 m）不算。
- 角色著色（`extractor/character_styles.py`、`CharacterMaterial.qml`、`character.frag`）可選攝影棚、終末地、少女前線 2、鳴潮或白銀之城。切換模型後會保留選定模式。白銀之城使用獨立的預覽光照，讀取材質的陰影強度與金屬度、粗糙度、環境遮蔽貼圖。詳見[預覽白塊與材質分流](silver_preview.md)。
- Blender 著色輸出（`extractor/shader_export.py`、`blender_shader.py`）：預設勾選「一併輸出 Blender 角色著色」。每個模型另有 `<名稱>.shaders/`，包含完整 GLB、相對路徑貼圖、材質對應表、著色器原始碼與獨立 Blender 建置腳本；設定 Blender 後會在背景建立並讀回 `<名稱>.shaded.blend`，貼圖和可編輯節點都封裝於檔內。原本 `.blend` 保留原有眼睛分層等結構。未設定 Blender 時保留完整資料包並明示尚未建立著色版；資料夾中的 README 提供重建命令。預覽不執行這個額外匯出。
- 找安裝（§7.1454，`extractor/locate.py`）：每個來源的安裝欄位有 `PathSpec.marker`（鳴潮 `Client/Content/Paks`、GF2 `GF2_Exilium_Data`、終末地 `Endfield_Data/StreamingAssets/VFS`）；`sources.require` 從填的資料夾往上（到特徵的層數）或往下三層找唯一一份，有好幾份就報錯不挑。掃描前的詢問先列 `locate.steam_installs`（登錄檔的 Steam 位置＋`steamapps/libraryfolders.vdf` 的每個遊戲庫，`steamapps/common/<遊戲>` 往下兩層）。
- 終末地的資產對照表（§7.1452）：`endfield.mapbuild.build(exe, Endfield_Data, work, meta)` 從安裝自動建，`endfield_source.ensure_maps` 在 VFS 檔案戳記不變且已建成時沿用；步驟與檢查見模組說明，可續跑。一批的 CAB 對照表少了的資料槽，只在 AnimeStudio 單獨讀那幾個槽時仍然找不到任何序列化檔與資產時接受（遊戲 2026-11 的更新有這種 bundle），列在該批收據的 `no_assets`、`build.json` 的 `slots_without_assets` 記總數；大小或 MD5 和索引不符的區塊整個不放進對照表、記在 `chunks_left_out`（2026-11-27 的遊戲修補留下一個這樣的 StreamingAssets 區塊），指進它的指標查不到就報錯（IslandLife §7.1614）。打包版內建 AnimeStudio（`tools/AnimeStudio`，MIT）與 .NET 10（`dotnet`），`bundled.py`；`build.py --dotnet <資料夾>`（預設 `DOTNET_ROOT`）。
- 終末地（`endfield_source`，§7.1446 時的版本）：要安裝、AnimeStudio CLI 與研究套件從這個安裝建的 `meta`；工具不自己建表（現行遊戲單趟建表會 OOM，
  不帶 `--filter_data` 會讀進被取代的資料槽，§7.1070 是分 255 批建的），讀表後用 `CabIndex.outside` 核對區塊路徑都在所指的安裝底下。
  掃描 `PL.select(…, ["chara"])` 全部列出；匯出不判範圍（§7.1455，擁有者 2026-11-02：遊戲原本的模型），轉進工具自己的倉庫
  （`endfield_source.own_store`：`store.DIR_ENV` 釘在 `assets_cache/extractor/endfield_store`，不查 `Charas`），遊戲的倉庫與範圍規則不受影響。
  寫檔是 `endfield.fbx_export.write_one(…, blend=True)`：FBX 寫出與讀回之外，同一個場景另存 `.blend`（貼圖打包），
  再開一次核對網格、骨架與「沒有不在檔內的圖」（`blend_problems`）。
- 鳴潮（`wuwa_source`）：要遊戲資料夾、`tools/wuwa_cli` 建出的讀取器（`.exe` 直接跑、`.dll` 經 `dotnet`）、.NET 10 資料夾與 AES 金鑰檔。
  掃描用 `raw-list` 抄出 `wuthering_waves.scope.FILES`（角色、預載、繁中語言表與四份 JS 讀取器），再用 `json` 讀模型表
  （`assembly.MODEL_TABLE`），都放在 `assets_cache/wuthering_waves/config`，封存檔的數量／大小／時間不變就不再讀（`extract.install_stamp`：讀取器掛載的 `Client/Content` 底下每個 `.pak`／`.sig`／`.utoc`／`.ucas`；3.8.0 起 HD 資源包在 `Content/HD`，只數 `Content/Paks` 時它單獨更新會被當成沒變，IslandLife §7.1508）。
  `scope.read_scope` 照遊戲自己的 getter 讀 FlatBuffers 列，`assembly.display_models` 照角色選單的組法每個主網格一列，
  再去掉 `converted.scope.EXCLUDED_WUWA`。
  匯出：每個部件 `mesh` 傾印到 `assets_cache/wuthering_waves/source/<部件>`（已有成功的 `export.json` 就不重讀），再對這些部件跑 `metadata`；
  `wuthering_waves.source_scene.assemble` 組成 `cases/<編號>`，`tools/wuwa_source_blender.py` 的 `build` 建 `.blend`／FBX、`check` 讀回
  （FBX 與開回的 `.blend` 都要在 0.05 mm、骨頭 0.01° 內，`.blend` 裡不能有不在檔內的圖），通過才複製出去。
  沒有插槽的模型表子件跟著角色的姿勢走：骨架跟主網格一樣就照舊核對；只有主網格的一部分骨頭時（Unreal 的 leader pose 照骨名對；莉莉的瓶子 `ELiliPingziMd10011` 是她 367 根裡的 18 根），`source_scene.leader_subset` 要每根都在主網格裡、父骨是主網格裡它的祖先、關節在 0.01 mm 內、rest 框架在 float32 雜訊內（1e-4），頂點照主網格的骨頭重編號後再過同一個蒙皮界限；不然照舊報「not on the primary's skeleton」。
  材質的底色：`MainTex`、聲痕的 `D`、分層特效的 `BaseCol`、玻璃（半透明＋`BaseColor`）之外，液體（瓶中液 `MI_…Yeti`：漫反射槽只有引擎 1×1 白圖，顏色是 `WaterColor_Down`／`_Middle`／`_High` 三段漸層）畫中段的顏色（`authored_liquid_color_preview`，預覽的選擇：漸層本身不畫），三段顏色與位置參數記在材質的 `liquid`。
- `.glb`（§7.1447）：`polylode.interchange.glb.write` 讀三個來源共用的交換文件與陣列寫出，`write_checked` 在有 Blender 時以
  `tools/ef_fbx_blender.py` 的 `glb` 模式讀回（門檻同 FBX，`readback_problems`）；`.glb` 不需要 Blender，`.blend`／FBX 需要（`sources.blender_for`）。
  獨立的規格檢查用 Khronos 的 glTF-Validator（npm `gltf-validator`，在自己的資料夾裝，不進專案）。
- FBX（§7.1448）：`polylode.interchange.fbx.write` 從同一份交換場景寫 FBX 7.4 二進位，`write_checked` 一律用 `endfield/fbxfile.bone_errors`
  量檔內骨頭與綁定矩陣（0.01 mm／0.01°），有 Blender 時再以 `check` 模式匯入量（`glb.readback_problems`）。只有 `.blend` 需要 Blender（`sources.NEEDS_BLENDER`）。
  第三方讀取器的檢查用 three.js 的 FBXLoader（npm `three`，Node 裡把貼圖載入換成空殼），裝在自己的資料夾，不進專案。
- FBX 的旁檔（IslandLife §7.1481 要的，`interchange/sidecar.py`）：`sources.write_own` 寫完 FBX 就在旁邊寫 `<名>.islandlife.json`
  （`schema` `polylode.islandlife-sidecar`、`version` 1；欄位移動或改義就跳版本），FBX 是唯一格式時也寫。讀的是 FBX 用的同一份交換場景，
  寫不出的值寫 `null` 加原因，不猜：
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
  - 2026-11-13 加進 version 1 的欄位（沒有搬動或改義既有欄位，讀第一版的程式讀到的值不變；`weapon` 是新的角色值，
    不認得它的讀者當成用不上的角色處理，和 `unknown` 一樣）：
    - 鳴潮卡通材質（`MSM_ToonCommon`、`MSM_ToonFace`、`MSM_ToonHair`）的 `skin_band`（`wuthering_waves/skin_band.py`，見下面「鳴潮的皮膚帶」；臉與頭髮是 2026-11-17 加的，IslandLife §7.1525）：`status`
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
    - 眼睛的 `eye`（IslandLife §7.1491，見下面「眼睛」）：`game`、`status`（`baked`；`null` 加 `reason` 是遊戲的程式在這裡跑不了）、
      `source_base`（未烘的底色圖：FBX 帶的是烘過的）、`maps`（角色 → 材質的貼圖名：`source_base`、終末地 `matcap`、
      GF2 `specular`／`add`／`multiply`、鳴潮 `emission`）、烘了什麼、怎麼看（正面、燈 1）。終末地另有程式的 keyword、
      純量、顏色與 `clipped_texels`；GF2 有 `terms`（程式的式子）、`values`（`_ShadowIntensity`、`_SpecularIntensity`、
      `_FinalTint`）、`layers`、`add_scale`、`multiply_clipped_texels`；鳴潮有 `base_color`（受光）、`emission`（不受光、強度）
      與 `evidence`（跑過的 base pass、各貼圖的 address、靈敏度測試、`HeightLightMap` 各通道的作用）。GF2 的 `eye_layers_baked`
      照舊；`eye` 的眼睛底色在 FBX 裡換成烘過的那一張（`EyeLayers_BaseColor`、`EyeProgram_BaseColor`、`EyeBasePass_BaseColor`）。
  - `expressions`：形狀鍵的表情就是 FBX 的 BlendShape（`shape_keys` 列名字與部件）。終末地的臉部控制、情緒與姿態預設是骨頭驅動的
    （它的模型沒有形狀鍵），寫成 `bone_poses`：每個表情動到的骨頭在 FBX 空間的局部變換（3×4，同 FBX 的 `Lcl`）、材質值（表情圖索引）與控制項；
    不烘成形狀鍵，因為形狀鍵是靜止網格上的固定位移，頭一動或兩個表情疊加就和骨頭重複移動。只匯出 FBX 時，終末地也照 `expressions` 設定算這些（不算姿勢）。
  - `rbf`（2026-11-16 加進 version 1，IslandLife §7.1514，細節 `docs/sidecar_rbf.md`）：鳴潮骨架的 `RBFDriver`（驅動骨、基準骨、targets、驅動的形狀鍵、
    `WeightModifier` 原樣、量到的解法與遊戲的 `RBFPrecomputations` 權重表，表和解法的差寫在 `table.max_error`）與動畫藍圖的 `AnimNode_PoseDriver`
    （來源骨、`FRBFParams`、targets 的旋轉與 `TargetScale`、姿勢資產裡被驅動骨的加法變換），向量與旋轉另寫一份在 FBX 骨頭框架。
    匯出時由 `wuwa_source._rbf` 讀骨架、預算表、動畫藍圖與姿勢資產，快取在部件資料夾的 `rbf/read.json`；終末地與 GF2 寫 `unread`。
  - 終末地的輸出資料夾原本整個刪掉 `textures/`（交換場景的暫存圖），現在只刪場景列的那些檔，旁檔的貼圖留下。旁檔用緊湊 JSON：
    EndminF 303 個表情佔大半，縮排時 8.5 MB、緊湊 3.6 MB。
- Autodesk FBX SDK 讀回（§7.1449）：`<裝了 fbx wheel 的 Python 3.11> tools/fbx_sdk_check.py <檔.fbx> <場景.json>`。SDK 是 Autodesk 的，
  從它的 FBX SDK 頁下載 `fbx2020311_fbxpythonsdk_win.exe`，用 7-Zip 解出 `fbx-2020.3.11-cp311-none-win_amd64.whl` 裝進自己的 venv（加 numpy），
  不進版控也不進發行物。印一行 JSON：`imported`／`status`、軸與單位、骨頭全域靜止偏差與父骨、`parts_bad`（控制點、多邊形、蒙皮、權重頂點、
  形態鍵、UV 組、法線任一不同的部件）、`bind_mm`、貼圖數、SDK 解出的內嵌圖（`<檔>.fbm`）與底色圖的縮放／偏移（`placements`）。
- 既有轉出物（`converted_source`）：讀所選資料夾底下三個 `*_Converted/covered_models.json`，清單記的是絕對路徑，
  照資料夾名之後的那一段對回所選資料夾；鳴潮套 `converted.scope.EXCLUDED_WUWA`（`converted/build.py` 也從那裡讀）。
  複製後逐檔比對清單的 `*_sha256`，不同就刪掉複本並報錯。
- 打包版在 `%LOCALAPPDATA%/Polylode` 下有自己的倉庫與快取；要讓它讀 checkout 的終末地倉庫，設 `ISLANDLIFE_ENDFIELD_DIR` 與
  `ISLANDLIFE_ENDFIELD_CHARAS_DIR`（後者指 `Charas/Endfield`，只設前者會關掉 `Charas` 查找）。子行程把標準輸出固定成 UTF-8（主控台的 cp950 放不下所有角色名）。
- 建置：`python build.py [--jobs N]`（預設 8 個 C 編譯器；每個都在 guard 的同一個上限裡，失敗時已編好的留在 Nuitka 的 clcache，再跑會接續）。
  只收 `polylode.extractor`，轉換器靠 import 跟進；執行時不載入的 `scipy.stats` 等與 `polylode.game`／`ui`／`endfield.seams` 不跟進；
  `UnityPy.classes.generated`（31 MB 的 C 檔，單獨也編不進 9 GB）以 `.py` 放在程式旁、由 `blender_files.load_source_modules` 載入；
  PyOpenGL 的 Cython 加速模組不收（編進去會 `KeyError: '__reduce_cython__'`）。結果 `dist/ModelExtractor/`：exe 80 MB、整個資料夾 245 MB、664 個檔。
- Blender 用的原始檔：建置把 `polylode/` 與 `tools/` 裡的 Blender 腳本（`blender_files.REQUIRED`）原樣複製到程式旁邊，
  因為 Blender 以 `.py` 執行 worker、GF2 匯出也用它們的位元組簽章；之後跑 `--selftest`。`--check-only` 只做複製與自檢。

## 終末地沒有底色圖的材質：執行遊戲自己的 shader 烘焙（`endfield/vfx_bake.py`、`endfield/shader_code.py`）

寫出器靠底色圖畫材質。沒有底色圖的材質（特效 shader `HGRP/CharacterNPR_VFX`：Si 的翅膀、尾端的光環、潛能特效）以前寫成沒有貼圖的灰白平面。
現在在 `fbx_export.scene_document` 寫出交換文件後（`.blend`、glb、FBX 三條路都經過這裡）由 `vfx_bake.complete` 補齊：

1. **shader 程式碼**（`shader_code.py`）：匯出器把 `Shader` 物件寫成 JSON；每個 sub-shader 的 D3D11 blob 是 LZ4 分段、開頭一張
   `(offset, length, segment)` 項目表，項目是程式（各階段的 DXBC）或參數區塊（每個常數緩衝的變數與 byte offset、每個資源在像素／頂點階段的 slot）。
   依材質的 keyword 挑 pass（`ForwardOnly`／`UniversalForward`／`SRPDefaultUnlit`）裡「包含全部 keyword、多餘的最少」的變體。快取裡沒有的 shader
   第一次由 `endfield_source._fetch_shaders` 從安裝取出（存在倉庫的 `shaders/`）。
2. **只烘不打光的 pass**：pass 的 `RenderType` 含 `Unlit` 才烘，它的輸出就是畫出來的顏色；打光的 pass 烘下去會帶進這個程式自己選的燈，拒絕。
3. **執行**：先在每個三角形角上跑頂點階段（網格的位置、法線、切線、頂點色、各組 UV 照語意餵入；蒙皮在靜止時由 `unity_LODFade` 跳過），
   輸出照重心座標內插到底色格的每個像素，再跑像素階段（鳴潮的直譯器 `wuthering_waves/shaders/vm.py`，現在也保留 `o#` 輸出）。
   網格沒有頂點色時讀白色（Unity 對缺少的 COLOR 給白，也是 Si 的翅膀在遊戲裡看得見的唯一值：顏色的 alpha 就是它的覆蓋率）。
   其他網格沒有的輸入（切線、蒙皮權重、UV 的 zw）各以 0 和 1 試跑，顏色差超過 0.02 就不烘。
4. **常數**：材質的常數緩衝（`UnityPerMaterial`、`_Globals`）依變數名從材質讀，沒有就用 shader 宣告的預設值，再沒有就是 0（Unity 的材質緩衝初值）。
   其他緩衝只給 `vfx_bake.FRAME` 列的靜止畫面值：單位矩陣、時間 0、沒有鏡頭淡出與 LOD 交錯、曝光 1、反向深度的 `_ZBufferParams`、頂點動畫關閉
   （`_DisableAnimateVert` 1：匯出的是靜止姿勢）、沒有霧（指數霧、大氣霧、體積霧的參數全 0；體積霧由 `_VolumetricFogParams0.z > 0` 開關）。
   霧的值用實驗確認：同一個 `_USE_FOG` 材質拿掉這個 keyword 再烘，結果逐像素相同。畫面貼圖給一個像素：`_CameraDepthTexture` 遠平面 0、
   `_IntegratedLightScattering` (0,0,0,1)。讀到 `FRAME` 以外、沒有值的變數就不烘。
5. **混合**：照 pass 宣告的混合因子讀輸出：`One, OneMinusSrcAlpha` 是預乘、`SrcAlpha, OneMinusSrcAlpha` 是一般 alpha；其他組合不烘。
   預乘輸出裡 alpha 是 0 卻有顏色的像素（`_BlendMode` 1：只把光加到後面，21 個角色的 32 個特效裡有 16 個是這樣）在 glTF 沒有加亮混合可用，
   改成「覆蓋率 ＝ 亮度、顏色 ＝ 加上去的光 ÷ 亮度」（`straight`）：加上去的光照樣在，但後面的東西會暗 (1 − 亮度)，遊戲不會。寫法是 glTF 畫不打光表面的方式：底色係數黑、底色圖的 alpha 是覆蓋率、顏色當發光（超過 1 的部分縮進貼圖，倍數寫成
   `KHR_materials_emissive_strength`／FBX 的 `EmissiveFactor`／Blender 的 Emission Strength）。
6. **角色 shader 的發光**（`npr_emission`）：`HGRP/CharacterNPR`、`_Hair`、`_Skin`、`_Eye`、`_LiquidAg` 的 ForwardLit 在 `_EMISSION` 時都加上
   同一項 `_EmissionMap`.rgb × `_EmissionColor` × `_EmissionBrightness`（逐支讀過）；視差水晶那一項只讀了主體 shader。主體 shader 的 ForwardLit 在打光後的顏色上加上 `_EmissionMap`.rgb × `_EmissionColor` ×
   `_EmissionBrightness`，以及（`_PARALLAX_MAP`）`_ParallaxTex`.r × `_ParallaxColor` × 底色 alpha × `_BaseColor`.a；視差圖照視線步進的位置取樣，
   正面看就是它自己的平鋪位置。Si 的角就是這樣：一層淡的發光圖，加上底色 alpha 標出的水晶。烘成發光圖寫出。
7. **不需要烘的情況**：疊加陰影層（`HGRP/CharacterNPR_OverlayShadow`）沒有貼圖時，寫出器用它的色調乘上去（§7.1455），算可畫；
   每個 pass 的顏色遮罩都是 0（`Effect/VFXTransparentDepthOnly`：只寫深度；遮罩常是材質屬性 `_ColorMask`，要讀材質的值，render state 裡的 0 只是佔位）、或混合是 (Zero, One)（不改變畫面）就照遊戲不畫顏色、設為不可見；打光的 shader 沒有綁底色屬性時
   （`shading.base_property`，例：Purrche 的 `_BaseMap`），遊戲取 shader 宣告的預設貼圖（`white`／`black`／`gray`…）乘 `_BaseColor`，
   寫成定色，`_BaseColor` 的 alpha 只在 `_ALPHABLEND_ON` 時算（Purrche 那個是 0：透明）。
8. **烘不了的材質不畫灰白**：標成 `native_surface_unmapped` 並寫下原因（`unmapped_reason`），三種格式都畫成透明，記錄列出原因。
9. **快取與速度**：結果依規則版本、shader、材質與網格存在倉庫的 `baked/`，同一次匯出的 `.blend` 與 glb／FBX、下一次匯出都重用。
   缺的輸入與螢幕位置的影響都先在 4096 個抽樣點上試（`PROBE`）；結果和螢幕位置無關就只跑一個位置。直譯器的逐分量指令只算目的遮罩的分量
   （`vm.ELEMENTWISE`）。Si 的翅膀 21.7 秒 → 4.0 秒，結果逐位元相同；鳴潮的覆蓋率也照同樣的抽樣決定螢幕位置（有抖動的仍跑十個），
   「心」重烘的兩張圖與舊結果逐位元相同。

## 鳴潮的裁切材質：執行遊戲自己的 shader 烘焙覆蓋率（`wuthering_waves/shader_bake.py`、`shaders/`）

鳴潮的裁切材質（`BlendMode` 1）透明度不一定是底色圖的 alpha。例如「心」的狐狸尾巴用毛髮 shader，透明度來自 `TypeMask`.R、
`Fur_Tex`.R（第二組 UV）、頂點色、螢幕空間抖動，有的組合甚至用受光顏色的亮度。每種靜態開關組合的編譯結果都不同，所以不寫成規則，
而是直接執行遊戲編譯好的 shader：

1. **shader map**：材質實例的 `.uexp` 嵌有自己的 shader map（凍結記憶體映像）。`shaders/inline.py` 從名稱表、修補表找出 uniform expression
   set（向量／純量 preshader、參數、2D 貼圖參數、preshader 位元組碼，在凍結內容裡首尾相接）。CUE4Parse 的傾印裡這些是空的。
2. **uniform buffer**：`shaders/preshader.py` 依 UE 4.26 的 `EMaterialPreshaderOpcode` 執行 preshader，用實例自己的參數值填出 Material
   uniform buffer（前面是向量，後面每 4 個純量一格）。遇到沒讀過的指令就報錯。
3. **shader 程式碼**：shader map 的雜湊對到 `ShaderArchive-Client_Chunk-PCD3D_SM5.ushaderbytecode`（`shaders/archive.py`；LZ4 壓縮）。
   選陰影深度 pass 裡最小、有 `discard` 的像素 shader。`shaders/dxbc.py` 讀 UE 的資源表（暫存器 → uniform buffer 資源；材質第 i 張
   2D 貼圖是資源 2i）、uniform buffer 名稱、輸入簽章，用 `d3dcompiler_47` 反組譯。
4. **執行**：`shaders/vm.py` 直譯 `ps_5_0` 組合語言，所有點同時執行，暫存器存原始位元，分支與迴圈用遮罩。數值規則照 Direct3D：`min`／`max` 遇到 NaN 回傳另一個運算元、saturate 把 NaN 變 0、`ftoi`／`ftou` 把 NaN 變 0 並夾在型別範圍內（「心」下身的閃光高光在零光向量下算出 NaN，用 NumPy 的 `maximum` 會一路傳到不透明度、把整雙腿丟掉；遊戲的 GPU 在 `max(…, 0)` 就把它變成 0）。對底色圖每個被三角形
   蓋到的像素，代入內插的 UV（UE 的 v 朝下）、頂點色、切線框架，從正面看（相機相對位置 −N、每點各自的視圖矩陣），在 10 個螢幕位置
   （涵蓋 5 種抖動圖樣）上執行，沒被丟棄的比例就是 alpha。大多 0／1 的材質用 0.5 裁切，有部分覆蓋的用半透明。
   **UV 重疊**：一張圖每個像素只能放一個覆蓋率，但三角形可能疊在同樣的像素上、覆蓋率卻不同（頂點色或其他 UV 不同；
   「心」耳內的不透明視差毛髮卡片疊在毛絲卡片上，只取第一個三角形時卡片被切成灰色碎片）。所以每個（像素, 三角形）都算；
   每張圖由還沒放好的三角形先到先得填滿，自己的取樣和圖平均差超過 0.25 的三角形移到下一張（`_layers`，最多 4 張）。
   第 k 張圖給材質的複本 `<材質>_Overlap<k>`，那些三角形搬到自己的部件 `<部件>_Overlap<k>`（一個部件一個材質，和 `split.by_material` 一致，
   形態鍵跟著搬）。左右鏡像的島覆蓋率相同，會留在同一張。為了不讓重疊的地方重跑 shader：每個像素先跑第一個三角形，每個三角形再抽 6 個
   自己的取樣比對，只有不一致的三角形整個重跑（`_covered`），其餘直接用那個像素的值。
5. **執行期欄位**：給的是遊戲預設畫面在 UE 4.26 View／Primitive uniform buffer 的值，每一格都從 shader 的用法認出來（`shader_bake.RUNTIME`／`FRAME`）：
   View [12..15] 視圖矩陣（每點各自朝 −N 看）、[36] ClipToView 第一列 1（90° 視野）、[67]／[70] 相機位置 0（座標以相機為準）、
   [134] 視窗原點、[148] 遊戲時間、[149] mip 偏移、[158] 影格都是 0、[144] `DiffuseOverrideParameter` (0,0,0,1)、[147].w 1；
   Primitive [0..3] LocalToWorld 單位矩陣、[4].w 行列式符號 1、[27] 自訂資料與 [33] 濕度 0；材質參數集合用資產的預設值；第 i 個 `MaterialCollection<i>` 是實例 shader map 裡依 `StateId` GUID 排的第 i 個集合（`shader_bake.collections_in_map`），不是根材質 `ParameterCollectionInfos` 的順序——椿的眼睛兩者相反，照根材質排會讀到別的參數（§7.1491 改，覆蓋率與皮膚帶的快取版本跟著跳）。
   讀到這以外欄位的 shader 不烘（之前 LocalToWorld 留 0 時，「心」下身的距離算成 NaN、腿整段不見）。
   shader 讀了網格沒有的輸入（頂點 shader 算出的自訂 UV，輸入簽章的 Used 欄）時，先用 2 萬個點各以 0 與 1 試跑，結果變動超過 1% 就不烘。
6. **快取與失敗**：遊戲檔（約 1.2 GB 的封存檔、材質套件、上層材質與參數集合的 JSON）第一次由讀取器取出，放在
   `assets_cache/wuthering_waves/shaders`，依安裝狀態區分。烘焙結果依材質與網格快取。執行不了的材質照原本的裁切輸出，並在記錄說明原因。

### 鳴潮的皮膚帶（`wuthering_waves/skin_band.py`）

`MSM_ToonCommon` 開 `UseSkinMask` 的材質一個材質畫皮膚也畫衣服，base pass 把底色乘上 `lerp(1, SkinColor, f)`，`f` 是 1 的 texel 就是皮膚。
同一個 `f` 也把寫進 GBufferB 的 SSS 色從 `SubsurfaceColor` 內插到 `SkinSubsurfaceColor`（遊戲延遲卡通 pass 的 SSS 項讀它，IslandLife §7.1525），
所以臉（`MSM_ToonFace`）與頭髮（`MSM_ToonHair`）也讀：椿 10011 的 `Face` 讀頂點色 R `> 0.9`，Zanni 20011 與 Katixiya 10011 的 `Face` 讀 `TypeMask` R `> 0.9`，
三位的 `Hair` 是常數 0。臉與頭髮的帶不決定它們的角色（角色照著色模型）。
`f` 從哪裡讀、對什麼門檻，編在每個材質實例自己的 shader map 裡，所以不寫成規則，而是在遊戲編譯好的程式上量：

1. 用實例的參數算 Material uniform buffer（`shader_bake._frozen_values`）；`SkinColor` 一動就跟著動的 float4 槽是它的槽。
2. base pass 的像素 shader（讀 Material buffer、寫 7 個 GBuffer 目標的）裡，`add d, SkinColor, −1` 之後的 `mad r, f, d, 1`
   ——或編譯器不准融合時（`[precise]`）的 `mul r, f, d` 加 `add r', r, 1`——就是那個 lerp，`f` 的暫存器就此找到。
3. 用直譯器跑到那一條為止，每一道 lane 只掃一個輸入：`TypeMask` 的每個通道、頂點色 `COLOR0` 的每個通道，各在 [0, 1] 上取約 1 300 個值
   （平均格點、每個 8 位元值、以及 0.05／0.3／0.5／0.9 和它們上下相鄰的浮點數），另一個輸入固定 0 與 1；其他貼圖給常數，跑兩次（0.25、0.75），
   立即常數表（抖動表）的每次讀取也各給兩個值，結果不同就拒絕。`f` 跟著哪個輸入走，那就是帶的來源；跳變的位置就是門檻
   （格點有 0.9 與它上下的浮點數，所以分得出 `> 0.9` 與 `≥ 0.9`），跳變兩邊的值就是遊戲用的係數。不跟任何輸入走就是常數
   （`UseSkinMask_DYN` 關時的 `DefaultSkinFactor`）。
4. 一個 shader map 的所有 base pass 變體結果必須一致，否則寫 `variants_differ` 與各變體。

指令的 `[precise]` 修飾拿掉（只禁止重排，值相同）、`oDepthLE`／`oDepthGE` 當成深度輸出。結果依規則版本與材質 JSON 的雜湊快取在
`shaders/skin_band/`。2026-11-13 對 61 個鳴潮模型的 91 個 `skin_and_clothing` 材質（含 Polylode 拆出的 `_Overlap`／`_Strands` 複本）：
74 個讀 `TypeMask` R、`> 0.9`（50 個在 UV 0 取樣、24 個在 shader 自己算的座標上取樣，例如 Zanni 20011 的毛髮），6 個讀頂點色 R、`> 0.9`
（ChangLi 10011 `Cloth`、Jinxi 20011 `Up`、Kamola 20011 `Down`、Sanhua 10011 `Body`、Xiakong 10011 `Cloth`、Zanni 10011 `Cloth`），
11 個是常數 0（`UseSkinMask_DYN` 0），全部讀得到；係數只有 0 與 1。FBX 本來就寫出頂點色（`interchange/fbx` 的 `LayerElementColor`），
Sanhua 10011 `Body` 的 FBX 頂點色與交換場景逐值相同（R 全是 255，3 776 面都在帶內）。

**實例沒設 `UseSkinMask` 的 `MSM_ToonCommon` 也讀**（IslandLife §7.1492）：實例沒設的靜態開關是上層材質的值，編進實例自己的 shader map，
實例的 JSON 看不到；所以每個 `MSM_ToonCommon` 材質（觸痕特效除外，`is_target`）都照上面讀，旁檔的角色照讀到的結果定（`interchange.sidecar.slot_role`）：
讀到帶 → `skin_and_clothing`；係數常數 0 或 `no_skin_color` → `clothing`；常數 1 → `body_skin`；其他（`variants_differ`、讀不到）照舊 `unknown`。
`parameters` 裡實例沒設的開關寫 `value: null`（上層的值，看讀到的帶），不再當成關。shader map 根本沒有 `SkinColor` 參數 → `no_skin_color`；
沒有 7 目標 base pass 的半透明 shader map，改讀它所有讀 Material buffer 的像素 shader 中會往 `SkinColor` lerp 的那些，一個都沒有就是 `no_skin_color`。
直譯器讀得懂反組譯器的非有限常數寫法（`-1.#QNAN0`、`1.#INF00`）。
另加一段掃描：`TypeMask` 與頂點色以外的每張貼圖一起、每個通道沿同一個格點（帶的兩個輸入固定 0 與 1）。係數跟著這段走、或兩個常數填值
（0.25／0.75）讀出不同的係數，表示皮膚由另一張圖決定，改讀成**查表**（`table`，IslandLife §7.1502）：

1. 每個貼圖暫存器的每個通道與頂點色的每個通道都是輸入，給 8 192 道隨機的 8 位元值（種子固定 1502）；再對每個輸入各跑一次，只把它換成另一個
   隨機值，係數有任何一道變了，它就是係數跟著的輸入。
2. 跟著的輸入最多兩個（`TABLE_INPUTS`），而且都要是材質自己的圖（頂點色、別的 buffer 的貼圖拒絕：讀者沒有圖可查）；
   在三組隨機背景值與兩個抖動表常數上，把它們的每一對 8 位元值都跑一次，六張表要完全相同，而且要給出第 1 步每一道隨機值的係數。
3. 寫成 `otherwise` 與 `boxes`：表上最多的那個係數以外，連續的值合成閉區間（兩種輸入順序取盒子少的）。

圖的值以匯出的 8 位元 PNG 為準（遊戲取樣的就是 8 位元的 UNORM，ID 解碼是 `ftoi(v·255.5)`）。一個 shader map 只要有一個 base pass 變體跟著別的圖走
而讀不成表，整個材質就讀不出（寫 `null` 與原因），不拿其他變體頂替；各變體讀成的表不同 → `variants_differ`。`table` 而係數只有 0 與 1 →
旁檔角色 `skin_and_clothing`。

`_lerp` 找係數時，係數可以和差值在同一個暫存器（PlayerFemale 10011 `Up`：`add r9.yzw, SkinColor, −1` 之後 `mad r9.yzw, r9.xxxx, r9.yyzw, l(0, 1, 1, 1)`）：
差值是那個暫存器裡分量落在 `add` 寫的那幾個分量的運算元，係數是另一個。原本只比暫存器號，把差值當成係數，讀成常數；這是 §7.1492
「各變體不同」的來源之一（PlayerFemale 10011 `Up` 12 個變體中 4 個）。係數也可以直接是 Material buffer 的純量（Shouanren 10011 `Up02`、Fuludelisi 10011 `Cloth`／`Alpha`、Younuo 10011 `Alpha`：`mad r, cb4[85].zzzz, d, 1`，材質的常數係數）——§7.1492 的「lerp 寫法讀不懂」就是這一種，原本只認暫存器。快取版本 4 → 6。

PlayerFemale 10011 `Up` 讀成的表：輸入 `TypeMask` A 與 `RegionIDTex` R；`TypeMask` A < 128 時 R 的低四位元是 4 為皮膚（4、20、36…244），
≥ 128 時 R 為 4 或 64–79（高四位元是 4；高四位元是 0 時取低四位元）。和反組譯逐條對過：`ftoi(R·255.5)`、`and 15`／`ishr 4`，A ≥ 0.5 而高四位元
不是 0 時取高四位元，ID 和 `SkinMin`／`SkinMax`（4／4）比（`ID + 0.5 ≥ SkinMin` 且 `SkinMax ≥ ID − 0.5`），再和 `TypeMask` B 的帶取 max
（這個材質那一項是 0）。

2026-11-13 對 60 個案例的 252 個 `MSM_ToonCommon` 材質量（加掃描之前）：開關有設的 91 個照舊；沒設的 161 個中，13 個讀到帶（12 個 `TypeMask` R、1 個頂點色 R，
例如 Kanteleila 10011 的 `Up`／`Down`／`Cloth`——她的皮膚全在這三個沒設開關的材質裡）、7 個 `no_skin_color`（Zhezhi 10011 `Glass` 等）、
Yangyang 10011 `Body`（實例把 `UseSkinMask` 關掉）常數 1、106 個常數 0。常數 0 的 106 個裡有 89 個的 shader map 沒有 `UseSkinMask_DYN`、
材質有 `SkinMin`／`SkinMax`，25 個 `variants_differ` 也全是這一類：它們的係數跟著 ID 圖走（PlayerFemale、Lucy 10011 的 `Up` 實測），
加了上面的掃描後讀成 `null`、角色 `unknown`。另 4 個 lerp 寫法讀不懂（Fuludelisi 10011 `Cloth`）；1 個讀材質時索引越界（Xuanling 10011 `Down`）。

### 視差毛髮做成毛絲層（`wuthering_waves/fur_shells.py`）

毛髮 shader 的 `UseFurryParallax`（從「心」尾巴的 base pass 讀出）只作用在頂點色 alpha 0.4～0.6 的毛髮卡片上。**卡片本身是底面**，毛從底面往外長，
最高 `Height` × 0.01 UV；高度場是 `HeightMap`.R，在卡片 UV 上鋪 `HeightMapSize`（T）次。shader 從最高處沿視線往下走 n 步
（n = lerp(`MaxStep`, `MinStep`, |N·V|)，正面看是 `MinStep`）；在高度 t 時視線位於 uv + P·t，P = (V·T, V·B)/(V·N) × 深度。
第一個「毛比 t 高」的層決定像素的樣子；一層都沒有就落到卡片，照原樣顯示。往上長的時候有兩件事會移動毛：

- **邊緣淡出**：所有高度乘上 smoothstep(`ParallaxRimFadeMin`, `ParallaxRimFadeMax`, N·V)，越斜看毛越貼近卡片。
- **流向圖**：第 j 步（高度 t = 1 − j/n，j ≥ 1）查高度與顏色的位置，都偏移 m_j × (`FlowmapMap`.RG × 2 − 1) × `FlowMapInt` / n 個高度圖格，
  其中 m_j = `FurRootInv` × (n + 2 − 2(j − 1)) + (j − 1)。流向圖在 `FlowmapScale` × uv 取樣，所以毛會順著流向傾斜。

glTF／FBX 不能走視線，所以把同一個高度場做成幾何：卡片原地不動，上面在每個高度 t = k/n（k = 1…n−1）各放一層。
- 每層只留比 t 高的毛：`<底色圖>_strands.png` 的 alpha 是毛的高度（只在卡片有覆蓋的地方），第 k 層的裁切值是 k/n。
- 流向的傾斜做法是把各層的 UV 在每個頂點按該層的偏移量移動；流向圖在一個三角形內平滑的地方，結果是精確的。
- 邊緣淡出取決於視角：每層記在 `fur_rim_fade`，`.blend` 在 shader 裡用 Geometry 節點的 N·V 乘到高度上再裁切；glTF／FBX 沒有這種節點，毛從各個方向看都是全高。
- 世界深度是 UV 深度乘上每個頂點的「世界長度／UV 長度」。各層放在另一個部件（`<部件>_FurLayers`）。
- `Plane` 不是 0 的材質走法不同，沒有讀過，不做毛絲層（記錄裡會寫）。

「心」兩套都只有尾巴部件裡的白毛（袖口、耳內毛球）落在這個頂點色範圍，深度約 6 mm，7 層。尾巴本體是另外的毛絲卡片（頂點 alpha 0 或 1），由上面的覆蓋率處理。

## 眼睛：三個遊戲自己的眼睛程式（IslandLife §7.1491）

眼睛的高光是各遊戲眼睛程式的一部分，不是一般的貼圖。glTF／FBX 跑不了程式，所以照「疊不了的就烘進底下的貼圖」烘進眼睛的底色
（正面看、燈 1），材質帶 `eye` 記下未烘的貼圖與程式的值；預覽（`character.frag`，`character_styles.eye_style`）三個遊戲都照程式畫。

- **終末地**（`endfield/eye_bake.py`，只給 glTF／FBX）：`HGRP/CharacterNPR_Eye` 在 `_EYE_HIGHLIGHT` 下把 UV 圓 `|frac(uv) − ½| < ½`
  外的底色乘 `_EyeHighLightColor`（HDR），全部乘 `lerp(1, _EyeScatteringColor, base.a)`；`_MATCAP_ON` 用角膜圓頂法線
  `(q·−_MatcapNormalScale, √(1−|q|²))` 讀 `_MatcapTex`，`rgb·_MatcapColor.a + a·_MatcapColor.rgb`。烘的時候視差 0、相機的右與上沿著 u、v，
  超過 1 的截斷並計數（Pelica 8 848 個貼圖像素）。少一個值就不烘、寫原因。
- **GF2**（`gf2/eye_bake.py`）：`eye` 程式（pass 0、無 keyword 的變體，UnityPerMaterial 依位元組位移對名）沒有 ramp：
  `_MainTex ×（環境光 + 主光 × lerp(_ShadowIntensity, 1, saturate(N·L))）+ _Specularmap × _SpecularIntensity × N·L × 主光`，再乘 `_FinalTint`；
  開 `_MAIN_LIGHT_SHADOWS` 的變體 N·L 乘上投影。`eyeblend_add` 是 `貼圖 × _MainColor × _SpecularIntensity × (0.2 + 0.8·N·L·投影)`（只用光的方向、
  不乘光色），`eyeblend_multiply` 是 `lerp(1, 貼圖 × _MainColor, _SpecularIntensity)` 不受光。烘焙照舊把疊層與（全亮的）高光貼圖烘進底色，
  另把加法層（`EyeLayers_Add`，sRGB，乘 `add_scale`）與乘法層（`EyeLayers_Multiply`，線性）照眼睛自己的 UV 寫成貼圖。`_Specularmap` 預設黑，
  2026-11-13 的 168 個 `eye` 材質只有 5 個有。
- **鳴潮**（`wuthering_waves/eye_bake.py`，三種格式都用）：`MSM_ToonFace` + `UseEyeSDF` 的眼睛在 base pass 裡畫高光：`HeightLightMap`
  （`T_EyesSecondHeightLight*_EG`）在由 UV0、材質的位置／寬度／旋轉參數與頂點色 G（選兩個位置之一）算出的座標取樣，`EM` 給視差高度與
  另一個高光形狀。直接執行實例 shader map 的全部 base pass 變體（`shaders.vm`；整數位元指令 `ubfe`／`ibfe`／`bfi`／`imad` 是這次加的），
  在眼睛底色圖每個被三角形蓋到的貼圖像素上，正面看、時間 0、View 的發光倍率 1：`SV_Target3`（GBufferC 的底色，延遲的卡通光照會照到）寫成底色圖，
  `SV_Target0`（base pass 自己加的場景色，即 Unreal 的 emissive，不受光）寫成發光圖與強度。貼圖照資產自己的 `AddressX`／`AddressY`
  取樣（`GameFiles.address`；`TA_Clamp` 夾在邊緣，直譯器本身是 wrap），`HeightLightMap` 與 `EM` 都是 clamp——用 wrap 讀會把高光鋪滿整顆眼睛。
  沒寫在 `FRAME` 的 View／Primitive／ToonShadowLightData 槽一一給亂數、網格沒有的輸入給 0 與 1、螢幕位置移動，目標有變就拒絕；
  參數集合給資產的預設值（照 shader map 的順序）；全部變體（立即常數表兩個值）結果必須相同。兩眼疊在同一塊 UV、高光位置靠頂點色分開時，三角形照 `_layers`
  分到 `<材質>_Overlap<k>`（和覆蓋率同一套搬部件）。椿：12 個 base pass 變體一致，2 507 499 個貼圖像素、4 898 923 個取樣，
  兩張圖（594／38 個三角形），發光最大 1；在 4 096 個取樣上，`HeightLightMap` 的 R 只改底色（最多 0.049），
  B 只改發光（0.40），G、A 不影響。結果依規則版本、材質與幾何快取在 `shaders/eye/`，第一次約 3 分鐘。
  View 的發光倍率（3.8.0 在 `View[286].xyz`，3.7.1 在 `[285]`）是遊戲自己加在 Unreal View 上的成員：每一種材質的 base pass（不透明、半透明、地形、
  粒子）都把夾到 0 以上的 emissive 乘上它再寫進 `SV_Target0`，只有 primitive 的 `Primitive[42].w` 有值時跳過；沒有 Material 緩衝的 shader 都不讀它。
  給 1 就是遊戲跳過倍率的那條路：材質自己給的 emissive。它不是 pre-exposure——pre-exposure 在 `View[141].y`（`.x` 是 MSAA 取樣數、`.z` 是倒數），
  眼睛的 base pass 不讀（IslandLife §7.1567）。

## Silver Palace

選取啟動器目錄或包含 `SilverPalace/Content/Paks` 的遊戲目錄。掃描器先檢查 `Content/Paks`、`Saved/Paks` 與 `Saved/PersistentDownloadDir/Paks` 的 IoStore v7 標頭和公開索引。`Hero` 與 `Shader` 是封包數。`encrypted` 只計這兩類。各類 `Packages` 統計資產套件 ID，略過重複更新與 BulkData。套件可能是貼圖、骨架、材質或其他資產，不能直接當作人物數。

加密封存檔的讀取與匯出共用 `tools/wuwa_cli`（`tools/WuwaReader/wuwa.exe --game silver_palace [--usmap <映射.usmap>]`，使用 CUE4Parse 內建的 `EGame.GAME_SilverPalace`）：優先以標準 UE 5.4 AES-256-ECB 掛載（適用於 v1.0.1.0 Global 等版本），未掛載的加密封包再以 CBT2 `SilverPalaceAes`（AES／BLAKE3）重試；另附 `cue4parse_silver_palace.patch` 處理 1.0+ 標準魔數 `.pak`、未給金鑰時的掛載，以及略過 `FIoContainerHeader` 中 Silver Palace 自訂尾端的 `SoftPackageReferences`。Polylode 不附帶金鑰、也不繞過防作弊或保護機制：
- `tools.silver_palace_keys`：使用者提供的 AES 金鑰 JSON（`mainKey` 與各封包 GUID 對應的 `dynamicKeys`），或在介面直接貼上金鑰字串／JSON 寫成 `%LOCALAPPDATA%\Polylode\silver_palace_keys.json`；自動搜尋只讀檔名含 `silver` 的有效 JSON，不與鳴潮金鑰混淆。
- `tools.silver_palace_usmap`（選填）：若目標版本封包屬 UE 5.4 未帶版本屬性，提供對應 `.usmap` 映射檔供反序列化。
- 掃描（`scan_schema` 2）以 `index` 掛載並回報已解鎖／未解鎖封包與缺漏的 Hero GUID，優先以 `silver_palace.extract.hero_models` 將 `ArtRes/CharRes/Hero/<Hero>/<Outfit>/Role/Meshes/Combat/SK_*` 依角色與衣裝分組（自動組裝 `Body01`、`Face01`、`Hair01`、`Hat01`/`Fur01`，次要髮型 `Hair02` 標記 `hidden`，`_State01_Body01` 獨立為變體，無戰鬥目錄時回退 `candidate_packages`），再以 `list-meshes` 驗證所有部件的 `USkinnedAsset`。
- 匯出對各部件快取 `mesh` 與批次 `metadata`，經 `silver_palace/source_scene.py` 的 `assemble` 合併主體與子骨架部件（支援同骨架、leader-pose 子骨架與共用加額外骨）、將 `/Game/` 與 `/Engine/` 對應回 `SilverPalace/Content/` 與 `Engine/Content/`、依 `BaseMap` 優先與過濾 HDR 特效色／粒子貼圖建材質，並以嚴格父子鏈核對產生 UE5 Mannequin 52 骨人形表；旁檔 `slot_role` 直接依 `BasePropertyOverrides`（`LocalLightToonType`、`TranslucencyPass`、`ShadingModel`、`BlendMode`）判定 `hair`、`body_skin`、`face`、`eye`/`eye_overlay`、`overlay`/`effect`、`clothing`。可輸出 `.glb`、`.fbx`（附 `.islandlife.json` 旁檔與 `.shaders/`）及（設定 Blender 時）`.blend`。

仍保留自有中介場景模式：將 `tools.silver_palace_scenes` 設成場景根目錄，每款造型置於 `<識別碼>/scene.json`，同目錄下保留 JSON 指定的 NPZ 和貼圖。格式範例見 `tests/test_interchange_glb.py` 的 `_scene`。掃描記下所有輸入的 SHA-256 摘要，來源有變動須重掃。未提供 AES 金鑰或中介場景時，角色數為零。
