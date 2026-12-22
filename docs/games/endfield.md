# 明日方舟：終末地

程式在 `polylode/endfield`，來源是 `extractor/endfield_source.py`。用隨附的 AnimeStudio 讀取，不需要金鑰。

## 資產對照表

安裝裡的檔案要先建立 CAB 與資產的對照表才讀得到（§7.1452）。`mapbuild.build` 分批從安裝建表，中斷後可以續跑；一次建完整張表會耗盡記憶體（§7.1070）。`endfield_source.ensure_maps` 在 VFS 檔案的戳記不變時沿用舊表。

- **必須帶 `--filter_data`**，否則會讀進已被取代的資料槽。
- **型別清單**：索引包含 `MonoBehaviour`。完成記錄與每批收據都比對型別清單，舊索引會重建，否則表情設定會一直查不到。
- **缺少的資料槽**：AnimeStudio 單獨讀那幾個槽仍找不到任何內容時才接受（遊戲 2026-11 的更新有這種 bundle）。記在該批收據的 `no_assets`，總數在 `build.json` 的 `slots_without_assets`。
- **損壞的區塊**：大小或 MD5 和索引不符時，整個區塊不放進對照表，記在 `chunks_left_out`。指向它的指標查不到就報錯（IslandLife §7.1614）。2026-11-27 的遊戲修補留下過一個。掃描的記錄會列出這些檔案；匯出碰到時，`endfield_source.damage_explained` 說明是哪個檔案、請使用者驗證遊戲檔案。
- 讀表後以 `CabIndex.outside` 核對每個區塊都在所選的安裝底下。

## 掃描與匯出

- 掃描列出全部的 `chara` 預製物。匯出的是遊戲原本的模型，不套用 IslandLife 的角色範圍。
- 轉換結果放在匯出工具自己的倉庫（`endfield_source.own_store`），不影響 IslandLife 遊戲讀的倉庫。
- 倉庫裡的模型記著它是用哪一版規則讀的（`extra["reading"]` ＝ `unitymesh.READING`）。`read_mesh` 保留的內容改變時把這個數字加一，
  舊的模型在下次匯出時會重新從遊戲讀一次；讀不到（遊戲已移除或檔案損壞）就沿用舊資料，並寫在記錄裡。
- `fbx_export.write_one` 從同一個場景寫出各種格式，並讀回核對。清理輸出資料夾時只刪場景列出的暫存貼圖，保留旁檔的貼圖。

## 姿勢（`poses.py`）

- 來源是角色自己的 `animations/ui/`，全部寫出；clip 自己標示循環（`m_LoopTime`）的排在前面。endminm 的 24 個裡有 10 個循環。
- 第一次匯出時用 `Pipeline.convert_clips` 從安裝解碼進倉庫，之後重用。
- 每格經 `rigscene.skinned` 換成匯出骨頭的座標框，保留縮放。只取剛體變換會丟掉它：jsspsi 的嘴唇縮到 0.35、瞳孔 0.16、眼睛高光 0.27，endminf 的牙齒 0.32、舌頭 0.41，臉差 8–12 mm。改用 `skinned` 後逐格比對差 0.00 mm。

## 表情

終末地的模型沒有形狀鍵，表情由骨頭驅動。匯出時以角色自己的臉部與耳朵設定，評估控制項、情緒與姿態預設。FBX 把它們寫進旁檔的 `bone_poses`，不烘成形狀鍵。

2026-11 更新後的安裝（`endfield/morph.py`、`endfield/poses.py`）：

- 每個臉部控制的紀錄在骨頭之後多了一份形狀鍵清單：個數，加上每筆 12 個位元組（識別碼、名稱雜湊、最大權重）。更新前的紀錄沒有這一段，兩種都讀。沒有讀它之前，所有角色的臉部設定都會因長度不符被拒，匯出 0 個表情。
- 目前的安裝讀出 82 份設定、18,447 個控制與 71 個材質值；另外 9 份耳朵或缺 CAB 的設定對不到唯一的模型。帶動形狀鍵的控制有 103 個：骨頭的部分照常輸出，形狀鍵的權重只留在 `<名稱>.expressions.json`。
- 更新後的安裝沒有共用的情緒與姿態資產，所以只輸出 `expression/control/…`（pelica 265 個）。舊安裝讀過的情緒不會被空表蓋掉。
- 臉部設定一次讀進所有角色，在共用鎖裡進行；`morph/made.json` 記著讀的是哪個安裝、用哪一版讀法，兩者都沒變就不再讀。

## 擺動鏈（`physics.py`）

預製物的 `BeyondBoneCloth` 與碰撞體元件寫進旁檔的 `physics`（[`sidecar_physics.md`](../sidecar_physics.md)）。

## 特效材質：執行遊戲自己的 shader 烘焙

模組：`vfx_bake.py`、`shader_code.py`。

寫出器靠底色圖畫材質。沒有底色圖的材質（特效 shader `HGRP/CharacterNPR_VFX`：Si 的翅膀、尾端的光環、潛能特效）以前寫成沒有貼圖的灰白平面。
現在在 `fbx_export.scene_document` 寫出交換文件後（`.blend`、glb、FBX 三條路都經過這裡）由 `vfx_bake.complete` 補齊：

1. **shader 程式碼**（`shader_code.py`）：匯出器把 `Shader` 物件寫成 JSON；每個 sub-shader 的 D3D11 程式碼是壓縮的分段，加上一張
   `(offset, length, segment)` 項目表，項目是程式（各階段的 DXBC）或參數區塊（每個常數緩衝的變數與 byte offset、每個資源在像素／頂點階段的 slot）。
   依材質的 keyword 挑 pass（`ForwardOnly`／`UniversalForward`／`SRPDefaultUnlit`）裡「包含全部 keyword、多餘的最少」的變體。快取裡沒有的 shader
   第一次由 `endfield_source._fetch_shaders` 從安裝取出（存在倉庫的 `shaders/`）。匯出器讀不了的 shader 不會中斷匯出：`shader_code.fetch`
   逐支重試、回傳原因，用到它的材質照第 8 點處理。
   - **2026-11 更新前**：分段是 LZ4，放在物件的 `m_CompressedBlob` 裡，項目表在第一段開頭。
   - **更新後**：`m_CompressedBlob` 只剩標記 `HGSCLRU\x01`。`m_DecompressedLengths` 之後多了每個平台一張未壓縮的項目表，以及指到封包 `.resS` 的 `StreamingInfo`；
     分段是 Zstandard，放在 `.resS` 裡。隨附的 `AnimeStudio.dll` 加了 [`tools/animestudio-shader-stream.patch`](../../tools/animestudio-shader-stream.patch)
     （接在上游 `f4f7ccb5` 加 IslandLife 的 `animestudio-vfs5.local.patch` 之後），把兩者寫成 JSON 的 `m_EntryTables` 與 `m_StreamedBlob`。
     重新建置：`dotnet build AnimeStudio/AnimeStudio.csproj -c Release -f net9.0`，再換掉 `tools/AnimeStudio/AnimeStudio.dll`。
     其他型別的輸出不變：隨機 40 個封包的 597 個物件，以及 shader 那一批（9151 筆）的對照表，換檔前後逐位元相同。
2. **只烘不打光的 pass**：pass 的 `RenderType` 含 `Unlit` 才烘，它的輸出就是畫出來的顏色；打光的 pass 烘下去會帶進這個程式自己選的燈，拒絕。
3. **執行**：先在每個三角形角上跑頂點階段（網格的位置、法線、切線、頂點色、各組 UV 照語意餵入；蒙皮在靜止時由 `unity_LODFade` 跳過），
   輸出照重心座標內插到底色格的每個像素，再跑像素階段（鳴潮的直譯器 `wuthering_waves/shaders/vm.py`，現在也保留 `o#` 輸出）。
   網格沒有頂點色時讀白色（Unity 對缺少的 COLOR 給白，也是 Si 的翅膀在遊戲裡看得見的唯一值：顏色的 alpha 就是它的覆蓋率）。
   其他網格沒有的輸入（蒙皮權重、UV 的 zw）各以 0 和 1 試跑，顏色差超過 0.02 就不烘。
   - **切線**：遊戲的每個網格都有切線（`m_Tangents`），0.1.20 以前沒有讀，用到法線圖與邊緣光的 7 個材質因此被當成「網格沒有的輸入」而不可見。
     `unitymesh` 讀進來時 X 與 w 都變號（鏡射 X 會讓外積反向）。核對：4 個模型匯出的 GLB 和由位置與 UV 算出的方向相比，切線中位數 0.99，
     副切線 99% 以上在正確的一側。切線也寫進 GLB 的 `TANGENT` 與 FBX 的 Tangents／Binormals。
   - **視線**：`_WorldSpaceCameraPos_Internal` 是原點，所以用到邊緣光（`_USE_FRESNEL`）的材質只有一個固定視角的結果，不會隨鏡頭改變。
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
   每個 pass 的顏色遮罩都是 0（`Effect/VFXTransparentDepthOnly`：只寫深度；遮罩常是材質屬性 `_ColorMask`，要讀材質的值，render state 裡的 0 只是佔位）、或混合是 (Zero, One)（不改變畫面）就照遊戲不畫顏色、設為不可見，這不算失敗（`NoColour`），記錄寫「遊戲也不畫它的顏色」；打光的 shader 沒有綁底色屬性時
   （`shading.base_property`，例：Purrche 的 `_BaseMap`；引擎的預設材質 `DefaultHGMaterial` 用 `HGRP/Lit`，屬性是 `_BaseColorMap`，見 `GENERAL_BASE`），遊戲取 shader 宣告的預設貼圖（`white`／`black`／`gray`…）乘 `_BaseColor`，
   寫成定色，`_BaseColor` 的 alpha 只在 `_ALPHABLEND_ON` 時算（Purrche 那個是 0：透明）。
8. **烘不了的材質不畫灰白**：標成 `native_surface_unmapped` 並寫下原因（`unmapped_reason`），三種格式都畫成透明，記錄列出原因。
9. **快取與速度**：結果依規則版本、shader、材質與網格存在倉庫的 `baked/`，同一次匯出的 `.blend` 與 glb／FBX、下一次匯出都重用。
   缺的輸入與螢幕位置的影響都先在 4096 個抽樣點上試（`PROBE`）；結果和螢幕位置無關就只跑一個位置。直譯器的逐分量指令只算目的遮罩的分量
   （`vm.ELEMENTWISE`）。Si 的翅膀 21.7 秒 → 4.0 秒，結果逐位元相同；鳴潮的覆蓋率也照同樣的抽樣決定螢幕位置（有抖動的仍跑十個），
   「心」重烘的兩張圖與舊結果逐位元相同。

## 眼睛（`eye_bake.py`）

眼睛的高光是遊戲眼睛程式的一部分，不是一般貼圖。glTF 與 FBX 跑不了程式，所以把正面看、燈 1 的結果烘進底色；材質的 `eye` 記下未烘的貼圖與程式的值，預覽照程式畫（IslandLife §7.1491）。

**終末地**（`endfield/eye_bake.py`，只給 glTF／FBX）：`HGRP/CharacterNPR_Eye` 在 `_EYE_HIGHLIGHT` 下把 UV 圓 `|frac(uv) − ½| < ½`
外的底色乘 `_EyeHighLightColor`（HDR），全部乘 `lerp(1, _EyeScatteringColor, base.a)`；`_MATCAP_ON` 用角膜圓頂法線
`(q·−_MatcapNormalScale, √(1−|q|²))` 讀 `_MatcapTex`，`rgb·_MatcapColor.a + a·_MatcapColor.rgb`。烘的時候視差 0、相機的右與上沿著 u、v，
超過 1 的截斷並計數（Pelica 8 848 個貼圖像素）。少一個值就不烘、寫原因。
