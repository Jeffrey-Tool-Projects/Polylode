# 鳴潮

程式在 `polylode/wuthering_waves`，來源是 `extractor/wuwa_source.py`。用 [`tools/wuwa_cli`](../../tools/wuwa_cli/README.md) 建出的讀取器讀封存檔，需要 AES 金鑰與 .NET 10；打包版已附讀取器與 .NET。

## 金鑰

封存檔用 `mainKey`（`0x` 加 64 位十六進位）與 `dynamicKeys`（`[{guid, key}]`）加密，每個遊戲版本可能不同。取得方式：

| 方式 | 說明 |
|---|---|
| 自動尋找 | 掃描、預覽、匯出前，在程式旁、`%LOCALAPPDATA%\Polylode`、安裝資料夾與上一層、下載、文件、桌面找金鑰檔 |
| 選檔案或貼上 | 貼上的金鑰會存成金鑰檔 |
| 自動取得 AES 金鑰（`--discover-wuwa-keys`） | 在本機遊戲程式裡找候選並驗證。有些版本找不到，見 [`TODO.md`](../TODO.md) |
| 下載公開 AES 金鑰（`--download-wuwa-keys`） | 使用者同意後從第三方專案下載 |

後兩種都要能解開安裝裡全部的加密封存檔才會寫入；失敗時保留原有的檔案。

## 掃描

1. `raw-list` 抄出 `scope.FILES`（角色、預載、語言表與四份 JS 讀取器），`json` 讀模型表，放在 `assets_cache/wuthering_waves/config`。
2. `scope.read_scope` 照遊戲自己的 getter 讀 FlatBuffers，取每個 `RoleType` 1、非試用的角色。
3. `assembly.display_models` 照角色選單的組法，每個主網格一列，再去掉 `converted.scope.EXCLUDED_WUWA`。

封存檔的數量、大小與時間不變就不重讀（`extract.install_stamp`）。它計入 `Client/Content` 底下每個 `.pak`、`.sig`、`.utoc`、`.ucas`：3.8.0 起 HD 資源包在 `Content/HD`，只看 `Content/Paks` 會漏掉它的更新（IslandLife §7.1508）。

## 匯出

1. 每個部件用 `mesh` 傾印到 `source/<部件>`（已有成功的 `export.json` 就不重讀），再跑 `metadata` 取得貼圖的色彩空間。
2. `source_scene.assemble` 組成交換場景。
3. `tools/wuwa_source_blender.py` 建立 `.blend` 並讀回，誤差要在 0.05 mm、骨頭 0.01° 內，而且沒有不在檔內的圖，才複製出去。

**跟著角色姿勢的子件**：骨架和主網格一樣時直接核對。只有主網格的一部分骨頭時（莉莉的瓶子 `ELiliPingziMd10011` 是她 367 根裡的 18 根），`source_scene.leader_subset` 要求每根骨頭都在主網格裡、父骨是它的祖先、關節差在 0.01 mm 內、靜止框架差在 1e-4 內，再把頂點重新編號。不符合就報「not on the primary's skeleton」。

**底色的來源**：

| 材質 | 底色 |
|---|---|
| 一般 | `MainTex` |
| 聲痕 | `D` |
| 分層特效 | `BaseCol` |
| 玻璃（半透明） | `BaseColor` |
| 瓶中液體（`MI_…Yeti`） | 三段漸層的中段 `WaterColor_Middle`。漫反射槽只有 1×1 白圖；漸層不畫，三段顏色與位置記在材質的 `liquid` |

## 姿勢（`poses.py`）

- **挑選**：角色資料夾的 `CommonAnim/UiAnim`，只取在模型自己骨架上、非 additive 的 clip，停留的排在前面。Unreal 的 AnimSequence 沒有循環旗標，所以看**首尾是否相同**：Xin 的 `_Loop` 首尾差 ≤ 0.02 cm／1.7°，`_Start`、`_End` 差 86–309 cm，門檻是 0.5 cm／2°。
- **解碼**：遊戲用 ACL 壓縮。讀取器的 `anim` 模式原樣寫出骨頭資料（`<k>.acl`），再用 AnimeStudio 附的 `acldb_zzz.dll` 解碼，避免另外用 CMake 建原生庫。標頭是 `0xAC11AC11`，每個 track 是 Unreal 空間的旋轉、位移、縮放。
- **座標**：和靜止姿勢走同一條路（鏡像、公分轉公尺、組合），再把蒙皮用的變換接到匯出骨頭（`rigscene.carried`），保留縮放。Xin 的武器在 `Ui_Chip_End` 被縮到 0 藏起來，去掉縮放就會以原大小出現。縮到 0 的軸畫成 `rigscene.LEAST_SCALE` 長。Xin 的 15 個 clip 逐骨比對差 0.0 mm。
- **不是 ACL 的序列**由讀取器解成 `<k>.bin`，`<k>.json` 記參考姿勢（`reference`）、哪些骨頭有 key（`keyed`）與各分量有沒有 key（`components`）。additive 的序列寫存著的差量，沒有 key 的分量是單位元（旋轉單位、位移 0、縮放 0），另記 `additive_type` 與 `base_pose`（IslandLife §7.1789）。

需要用這個版本的原始碼建出的讀取器；舊的讀取器會讓匯出缺少姿勢。

## 擺動鏈與姿勢修正

- `kawaii.py` 讀動畫藍圖的 KawaiiPhysics 節點，寫進旁檔的 `physics`（[`sidecar_physics.md`](../sidecar_physics.md)）。
- `rbf.py` 讀骨架的 `RBFDriver` 與動畫藍圖的 `AnimNode_PoseDriver`，寫進旁檔的 `rbf`（[`sidecar_rbf.md`](../sidecar_rbf.md)）。

## 裁切材質：執行遊戲自己的 shader 烘焙覆蓋率

模組：`shader_bake.py`、`shaders/`。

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

## 皮膚帶（`skin_band.py`）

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

## 視差毛髮做成毛絲層（`fur_shells.py`）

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

## 眼睛（`eye_bake.py`）

烘焙的理由同[終末地](endfield.md#眼睛eye_bakepy)，但鳴潮的三種格式都用烘過的結果。

**鳴潮**（`wuthering_waves/eye_bake.py`，三種格式都用）：`MSM_ToonFace` + `UseEyeSDF` 的眼睛在 base pass 裡畫高光：`HeightLightMap`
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
