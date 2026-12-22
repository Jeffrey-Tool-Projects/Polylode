# 視窗、預覽與分享

`polylode/extractor` 裡使用者看得到的部分怎麼運作，以及為什麼這樣做。套件的分工見 [`architecture.md`](architecture.md)。

## 視窗

- **文字**：原文是繁體中文，譯文在 `i18n.json`。視窗開著時才設定的文字用 `i18n.put` 寫（傳原文），換語言時才會跟著換。
- **樣式**：顏色與樣式表都在 `theme.py`。勾選與箭頭是 `ui/` 裡的圖，由 `tools/make_ui_marks.py` 畫出；`--selftest` 的 `ui_missing` 檢查它們有沒有隨附。
- **上次的清單**：`scans.py` 把每個來源的掃描結果存在設定檔旁的 `scans/<來源>.json`，下次開啟直接列出。來源的任何路徑改了，或打包版換了一版，就不用它。
- **停止**：`widgets.kill_tree` 連同子行程一起結束。預覽失敗或被停止時會刪掉它的快取資料夾，否則寫到一半的 `.glb` 下次會被當成預覽顯示。「重新轉換」寫在另一個資料夾，完成才取代舊的預覽。

## 匯出佇列

佇列依「同時匯出」（1–4，預設 2）同時執行幾個匯出行程。已在佇列裡的模型不會重複排入，因為兩個工作會寫同一個檔案。

**共用資料一次一個寫。** `shared_writes(<遊戲>)` 鎖住同一個遊戲的共用資料，掃描、預覽和匯出都拿同一把鎖；之後的組合、姿勢與寫檔各自平行。

| 遊戲 | 鎖住的資料 |
|---|---|
| 終末地 | 倉庫轉換、clip 解碼、shader |
| GF2 | 倉庫與 results 檔、clip 索引 |
| 鳴潮 | 設定表、部件網格、材質、shader 快取、檔案索引 |

**速度。** 下面的改動結果都和舊算法逐格或逐列比對過，相同（姿勢差 ≤ 7e-6）：

| 改動 | 之前 | 之後 |
|---|---|---|
| 姿勢一根骨頭的所有格一次算（`rigscene.skinned`／`carried`、GF2 `clips._locals`、鳴潮 `_native_locals`），一個 clip 只解碼一次；GF2 Clukay SSR01 整個匯出 | 約 5 分鐘 | 55 秒 |
| 終末地另把只有一個 key 的曲線放到同一個時間格（`poses.one_grid`），並把 clip 分給最多 6 個行程（`--pose-frames`）；jsspsi 25 個姿勢 | 167 秒 | 20 秒 |
| GF2 掃描沿用沒變的 bundle、解遮罩改用 numpy；8,059 個 bundle 的熱掃描 | 87 秒 | 8 秒 |
| GF2 冷掃描的索引與根節點檢查分給工作行程；200 個 bundle 的索引，6 個行程 | 10.6 秒 | 6.0 秒 |

工作行程啟動要 3–4 秒，所以索引超過 100 個 bundle、根節點超過 150 個才分出去。分段照順序接回，失敗的段改在本行程做。

## 預覽

選一列按「預覽」，會用匯出的同一種行程只寫 `.glb`（不經 Blender），放進 `assets_cache/extractor/preview/`，再由 Qt Quick 3D 的 `RuntimeLoader` 讀取。

**3D 檢視是另一個行程**（`view_host.py`）。Qt Quick 3D 會在算圖執行緒上一次讀完整個模型，21 MB 的模型會讓一格卡 2.4 秒；放在視窗的行程裡，整個視窗都會停住。`PreviewPanel` 用 `QWindow.fromWinId` 把它的視窗嵌進來，屬性與視角以每行一個 JSON 指令傳過去。顯示用的複本、模型範圍、檢視器的清單與檔案摘要都在背景執行緒讀取。

**光源**：前上方主光、背光、下方補光，以及正上方一盞（`preview.qml` 的 `topLight`，預設 0.6，隨「光」調整）。角色著色器（`character.frag`）使用固定的光向，不讀場景光，所以在最後一步另外為朝上的面加亮。

**取景的外框**：視窗先從檔案自己的資料算（`model_bounds`），載入完就能取景。別的工具寫的 FBX 若用了 7.5 版的紀錄、其他軸向、樞軸、前後旋轉或幾何變換，`fbx_bounds` 不自己推算，交給檢視：Qt 要畫過一格才知道每個模型的外框，所以 `preview.qml` 的 `sizing` 在畫出後量測並重新取景，再回報 `SIZED`。`tests/fbx_box.py` 寫得出這些 FBX，`tests/test_model_size.py` 核對。

**姿勢**：

- `RuntimeLoader` 把每個 glTF animation 做成一個 `Timeline`，只啟用第一個。`view_host.Poses` 載入後找出它們，回報 `POSES [...]`。尋找時略過關鍵格：GF2 Clukay 的 31 個姿勢有 57 萬個，全部找一遍要 12.7 秒。
- 換姿勢時先停用其他 timeline，讓動過的骨頭回到原處，再啟用選的那個。
- 姿勢可能把角色放到別處。GF2 的 `CommandCenterBackGround` 把 Clukay SSR01 移到旁邊 2.4 m，並放大 1.2 倍。所以每次換姿勢都依骨架的位置重新取景（`refit`）。離骨架中央超過靜止骨架 3 倍遠的節點不算，那是遊戲把部件送走藏起來（Cheyanne 的鞋在 217 m 外）。

**表情**：名為 `expression/…` 的動畫另列一個選單，回報 `EXPRESSIONS [...]`。選的表情在姿勢之後啟動、每格之後套用，臉部以表情為準。預覽直接讀 `.glb` 的完整權重時間軸，補上 Qt 匯入器省略的後段形狀鍵。

**角色著色**：可選攝影棚、終末地、少女前線 2、鳴潮或白銀之城（`character_styles.py`、`CharacterMaterial.qml`、`character.frag`），換模型後保留選擇。這是近似，不是遊戲的原始著色器。

**另存 GLB** 存的是快取裡的原始檔，不含預覽的燈光、目前的姿勢或預覽才有的隱藏效果。

## 模型檢視器

`viewer.py` 用同一個 3D 檢視，多了線框、背景、光與固定視角（`look(yaw, pitch)`）。它列出輸出資料夾的 `.glb`、`.gltf`、`.fbx`、`.obj`。glTF 的內容由 `model_info` 直接讀檔案的 JSON，共用同一個 POSITION 陣列的頂點只算一次。

## 分享

Discord 不顯示 3D 模型，連結只會顯示 Open Graph 卡片。所以每個模型寫成網站上的一頁：

| 檔案 | 內容 |
|---|---|
| `models/<名稱>/model.glb` | 模型，先用 `shown_copy` 拿掉隱藏部件 |
| `models/<名稱>/card.png` | 1200×630 的卡片圖，由 `preview.snapshot` 離屏畫出 |
| `models/<名稱>/index.html` | 用固定版本的 `model-viewer` 轉動模型的網頁 |
| 首頁、`models.json`、`site.js` | 所有分享的模型 |

共同規則：

- 單檔上限是 GitHub 的 100 MB。程式自己的資料夾會被拒絕當成網站。
- 一次分享多個模型時，檔案 4 個一起上傳，全部成一個 commit，清單只更新一次。
- 同一個網站的「讀清單、寫檔、commit」一次只有一個分享在做，否則後寫的會蓋掉前一個的模型。
- 倉庫裡已刪掉的模型不再列入。首頁的 `site.js` 在卡片圖載不到、模型檔又回 404 時，會拿掉那張卡片。
- 卡片從去掉動畫的姿勢複本畫（`posed(still=True)`），否則 Qt 要多建幾十萬個物件。60 秒內畫不出來就改用只有名稱的卡片，不讓整批失敗。

### 用 GitHub 帳號（`github.py`）

網站資料夾留空時走這條：

1. 用 GitHub 的裝置登入，只要求 `public_repo`。授權以 DPAPI 加密存在 `extractor/github_token.bin`，`github_account.json` 只有帳號名；token 不會印出來。
2. 在使用者的帳號建立公開倉庫 `polylode-models`，用 Git Data API 提交。有檔案超過 12 MB 時改用 Git 推送（淺層 fetch、裸索引），因為上傳 API 會拒絕較大的請求。GitHub 對太大的上傳也回 401，所以遇到 401 會先問 `/user`，確定失效才放掉授權。
3. 用 API 開啟 Pages 需要 `repo` 權限，程式不要求。它先看網站有沒有回應、試一次 API，不行就給使用者設定頁的連結。

### 用本機的網站複本（`share.py`）

網址由 origin 推得（`https://<帳號>.github.io/<倉庫>/`）。commit 只包含分享寫出的路徑，使用者自己暫存的變更不會被帶進去。

### Discord Activity

設定 `discord_activity` 後，網站首頁同時是該應用程式的 Activity。

- Discord 透過自己的代理（`<app id>.discordsays.com`）載入 Activity，而且只能連到對應的網站。所以 3D 檢視器與 Discord Embedded App SDK 都由網站自己提供（`extractor/web/`，固定版本並附授權）。`--selftest` 檢查它們有沒有隨附。
- 首頁以 `?frame_id=` 開啟時就是 Activity。點模型會在同一頁開啟，因為換頁會丟掉 SDK 要讀的 `frame_id`。
- SDK 的檔名用 `.js`，因為有些伺服器把 `.mjs` 回成 `text/plain`，瀏覽器會拒絕執行。
- `model-viewer` 至少要 4.1.0，它是第一個能把動畫疊在另一個動畫上（`appendAnimation`）的版本，表情才能疊在姿勢上。

測試用 `tests/test_github_share.py` 的假 GitHub。
