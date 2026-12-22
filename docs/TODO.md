# 待辦

只記還沒做完的事，做完的整段刪掉。§7.x 是 IslandLife 的逐節紀錄（`D:\Codes\IslandLife\docs\updates\`）。

## 需要實際操作確認

- **預覽與模型檢視器沒有在桌面上操作過**（§7.1455）。`--selftest` 在離屏載入 `.glb`；佇列、快速鍵與雙擊有自動測試。
  旋轉、平移、縮放、視角按鈕和刪除還沒有人用滑鼠操作過。
  - 自動取景（`preview.model_bounds`）用離屏算圖量過：GF2 Lenna、終末地 Zhuangfy、鳴潮 R2T1ShouanrenMd10011 各佔畫面 70–80%，置中。
- **打包版的鳴潮讀取器沒有讀過遊戲檔**。讀取器在 GitHub 的 runner 上從原始碼建出（CI 的 `wuwa-reader`）；本機用同一份原始碼建的 v8 版跑通過預覽（R2T1ShouanrenMd10011）。
  - 確認方法：Release 的 exe 留空讀取器欄位，預覽一個鳴潮模型。

## FBX

- **貼圖平移的方向**（§7.1449）。自寫的 FBX 用 Autodesk FBX SDK 2020.3.11 讀回過，終末地 jsspsi／ardelia、GF2 Groza、鳴潮 Rebecca 逐項相符，但還沒有在 Unity 或 Maya 的畫面上打開過。
  - 底色圖的縮放與偏移照 Unity 的 tiling／offset，寫進 `Texture` 的 `Scaling`／`Translation`。
  - Autodesk 的文件沒寫平移的正負方向：three.js 讀成 `uv×縮放+偏移`（和 Unity 一樣），Blender 的匯入器讀成 `(uv−偏移)×縮放`。
  - 確認方法：在 Unity 開 ardelia 的毛皮材質（`M_actor_ardelia_fur_02`，縮放 5.99×5.22、偏移 1.97／0.12），看貼圖位置對不對。

## 少女前線 2

- **IslandLife 的 GF2 轉換器還沒跟上 3.0**。從 3.0 安裝轉換前，要把 Polylode 這些改動一起搬過去：
  - `role_mesh` 的 GUID 補找與自帶網格；IslandLife 的 `gf2.convert` 沒有 `RoleMeshRes`。
  - 來源相依配方：29 筆重新指向 `_slg_skin_model`。IslandLife 的 `source_dependencies.json` 還是 2.x 的 21 筆，Polylode 有 31 筆。
  - 篩選看目錄。
  - 可見性：`parts.choices` 讀欄位 3 的 packed 資源編號、選項比對不看 LOD、`presentation.switched_on`／`shape_variants`、全空材質槽的 renderer 不轉、`palette.trim`。

## 鳴潮

- **本機自動取得 AES 金鑰的版本支援**。目前安裝的遊戲程式找不到可驗證的候選；3.8.0（2026-11-15 更新）驗了 27 個候選，沒有一個解得開全部加密封存檔（IslandLife §7.1508）。這一版改用「下載公開 AES 金鑰」，`_verify_and_publish` 驗過才寫入（IslandLife §7.1509）。要研究該版本的程式封裝後再擴充。
- **兩個材質讀不到 shader map，皮膚帶寫 `null`**（IslandLife §7.1502）：
  - Xuanling 10011 `Down`：實例自己設了 25 個靜態開關、套件 436 KB，`shaders.inline.read` 卻找不到凍結的資源（同模型的 `Up`、`Cloth` 讀得到）。
  - Calbrena 10011 `MI_Eye_OL`：實例沒有自己的靜態開關，畫的是上層材質 `M_Empty` 的 shader map。要讀上層材質的 shader map，並確認中間沒有別的實例改參數。
- **毛髮視差材質的皮膚查表沒有 UV**（IslandLife §7.1502）。Daniya 10011 `Cloth`（含毛絲複本）與 Mone 20011 的 `Up`／`Down`／`Cloth`（含疊層、毛絲複本）讀成查表，但 `RegionIDTex`、`TypeMask` 在 shader 算出的座標上取樣，`uv_set` 是 null，讀者沒辦法把表放到網格上。
  - 要讀出那個座標怎麼從網格 UV 與毛髮的高度場算（`fur_shells` 讀過同一個視差），寫進 `inputs`。
- **覆蓋率烘焙的貼圖一律 wrap**（§7.1491 發現）。`shader_bake` 的直譯器不看貼圖資產的 `AddressX`／`AddressY`。眼睛烘焙已改照資產讀，裁切材質的覆蓋率還沒有改，也還沒量過有沒有 clamp 的貼圖受影響。

## 眼睛烘焙

glTF／FBX 帶的是正面、燈 1 的結果（§7.1491）。

- GF2 `eye` 的視差偏移（頂點程式的輸出 × `_CorneaParallax`／`_SpecularParallax`）沒有讀，`_Specularmap` 照原 UV 取樣。
- 鳴潮眼睛 base pass 的 `EM` 視差在正面看是 0；側看時虹膜的位移只有預覽與 IslandLife 以外的讀者會缺。
- 終末地 matcap 用「相機的右、上沿著 u、v」的約定。左右眼 UV 若是鏡像，烘出的 matcap 會左右相反，還沒有對遊戲畫面比過。
