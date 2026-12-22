# Polylode

[English](../../README.md) · [繁體中文](README.zh-TW.md) · **简体中文** · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md) · [Français](README.fr.md) · [Deutsch](README.de.md)

**[下载最新版本](https://github.com/Jeffrey-Tool-Projects/Polylode/releases/latest)** ·
**[分步使用教程（繁体中文）](../zh-TW/guide.md)** ·
[英文教程](../guide.md) ·
[从源代码构建](#从源代码构建)

## 简介

Polylode 读取电脑上已安装游戏的角色模型，写成带贴图与骨架的文件：glTF（`.glb`）、FBX 与 Blender（`.blend`）。它是 Windows 桌面程序：扫描游戏、用 3D 预览查看模型、勾选想要的，然后导出。

[![介绍视频](../../Description/Images/intro_zh_TW.webp)](../../Description/Videos/intro_zh_TW.mp4)

**[▶ 观看介绍视频](../../Description/Videos/intro_zh_TW.mp4)**：从找到游戏到导出完成，大约一分钟（繁体中文界面）。

| | |
|---|---|
| ![扫描安装](../../Description/Images/zh_TW/scan.png) | ![模型列表与 3D 预览](../../Description/Images/zh_TW/preview.png) |
| *扫描安装* | *模型列表与 3D 预览* |
| ![一次导出多个模型](../../Description/Images/zh_TW/export.png) | ![模型查看器](../../Description/Images/zh_TW/viewer.png) |
| *一次导出多个模型* | *模型查看器* |

截图是英文界面。界面也有简体中文、繁体中文、日文与韩文。

## 支持的游戏

| 游戏 | 可以导出 | 需要准备 |
|---|---|---|
| 明日方舟：终末地 | 所有可玩角色 | 游戏安装 |
| 少女前线 2：追放 | 所有可玩角色的服装 | 游戏安装 |
| 鸣潮 | 所有可玩角色的展示模型 | 游戏安装与 AES 密钥文件 |
| 白银之城（Silver Palace） | 所有可玩角色的模型 | 游戏安装与 AES 密钥文件；`.usmap` 映射文件为选填 |
| 既有转出物 | `*_Converted` 文件夹里做好的模型 | 那些文件夹；每个文件核对 SHA-256 后复制 |

Polylode 不含任何游戏文件，也不附带密钥。

## 开始使用

需要 64 位的 Windows 10 或 11。只有 `.blend` 需要 Blender 4.x 或 5.x。

1. **下载**：到 [Releases](https://github.com/Jeffrey-Tool-Projects/Polylode/releases) 下载
   `Polylode-<版本>-windows-x64.zip`，解压到任何位置，运行 `Polylode.exe`。不需要安装，用到的东西都在文件夹里。
2. **找到游戏**：打开「**设置**」，选输出文件夹，点「**在 Steam 寻找游戏**」，或自己选安装文件夹。
3. **扫描**：打开游戏的页面，点「**扫描安装**」。每个游戏的第一次扫描最久；列表会保留，下次打开直接列出。
4. **预览**：选一行，点「**预览**」。左键拖动旋转、右键平移、滚轮缩放。
5. **导出**：勾选模型，点「**导出勾选的模型**」。文件在 `<输出文件夹>\<游戏>\<模型编号>\`。

## 使用说明

### 扫描

| 游戏 | 第一次扫描 |
|---|---|
| 明日方舟：终末地 | 分批建立安装的索引，需要几十分钟。随时可以停止，下次会接着做 |
| 少女前线 2 | 建立游戏文件的索引，需要几分钟 |
| 鸣潮 | 从归档文件读出角色表 |
| 白银之城 | 打开加密的归档文件，并检查每个角色的部件 |

游戏更新之前，再次扫描会重用这些结果。「**停止扫描**」可以中途停止；新的扫描完成之前，原来的列表都还在。

### AES 密钥

鸣潮与白银之城的归档文件有加密，Polylode 需要你这个游戏版本的密钥：含有 `mainKey` 与 `dynamicKeys` 的 JSON 文件。第一次扫描、预览或导出前，它会在程序旁、`%LOCALAPPDATA%\Polylode`、安装文件夹与上一层，以及下载、文档和桌面寻找。找不到时会请你选择文件或粘贴密钥。

鸣潮页面还有两种方式：「**自动获取 AES 密钥**」搜索你自己的游戏文件（有些版本找不到），「**下载公开 AES 密钥…**」在你同意后从第三方项目下载。两种都会先用你的安装验证，通过才保存。

### 预览

模型的第一次预览需要转换，要几秒到几分钟；之后会直接打开。角色有姿势或表情时，会各有一个菜单，表情会叠加在选好的姿势上。「**着色**」可以在摄影棚灯光与接近游戏画面的着色之间切换。「**另存 GLB**」保存预览的文件；更新 Polylode 或游戏后，用「**重新转换**」重新生成。

### 导出

开始导出时，队列与记录会自动打开，并同时转换几个模型（「**设置 → 同时导出**」）。

- 「**停止全部**」与「**重试失败的**」作用于整个队列；在一行上点右键只处理那一个。
- 失败的模型会在记录里写出原因，其他模型照常进行。
- 双击完成的模型，会在查看器打开。

| 按键 | 作用 | 按键 | 作用 |
|---|---|---|---|
| 空格键 | 勾选选中的行 | F5 | 扫描 |
| Enter | 预览 | Ctrl+J | 显示或收起队列与记录 |
| Ctrl+F | 搜索 | Ctrl+1 … Ctrl+9 | 切换页面 |

### 查看与分享

「**模型查看器**」列出输出文件夹里的模型，也能打开任何 `.glb`、`.gltf`、`.fbx` 或 `.obj`。可以把文件拖进窗口任何位置，或把
`Polylode.exe` 设为「打开方式」的程序。它有固定视角、线框、深色或浅色背景，并列出 glTF 的内容。

「**分享到 GitHub Pages…**」把 `.glb` 发布成你自己 GitHub 账号里的网页，任何人都能在浏览器里转动模型。链接贴到 Discord 会显示带图片的卡片，网站也能作为 Discord Activity 使用。分享的内容都是公开的，请先确认你可以分享。步骤见[使用教程](../zh-TW/guide.md#share)。

## 文件内容

| 格式 | 内容 | 适合 |
|---|---|---|
| `.glb` | 游戏显示的部件，含骨架、形态键、姿势、表情与内嵌贴图 | 网页查看器与各种 3D 软件 |
| FBX | 同一个模型加上隐藏的部件（较低的细节层级、部件的其他版本）、内嵌贴图与 `.islandlife.json` 数据文件 | Blender、Unity、Maya |
| `.blend` | 和 FBX 相同，材质层保留为真正的图层 | Blender |

- `.glb` 与 FBX 由 Polylode 自己写出。设置 Blender 后，每个文件都会再用 Blender 读回核对。
- 材质按各游戏自己的着色器规则处理：裁切、透明、眼睛高光与自发光。格式装不下的效果会烘焙进贴图。
- `.islandlife.json` 存放 FBX 装不下的数据：人形骨骼表、材质原值、摆动链与碰撞体。游戏没有提供的值会写成缺少，不会猜测。
- 白银之城导出时另有 `.shaders` 文件夹，含贴图与 Blender 角色着色。其他游戏可以在设置里开启。

## 遇到问题时

| 看到的情况 | 怎么处理 |
|---|---|
| 扫描、预览或导出前要求选择文件 | 缺少必要的文件。鸣潮与白银之城要的是 AES 密钥文件：选择文件或粘贴密钥 |
| 「…」还没有设置，或「…」不存在 | 到「**设置**」修正那个路径 |
| 没有 `.blend` 文件 | 到「**设置**」指定 Blender 可执行文件 |
| 游戏更新了 | 重新扫描；旧的预览点「**重新转换**」 |
| 其他问题 | 打开「**队列与记录**」，那里保留任务输出的每一行 |

设置与缓存都在 `%LOCALAPPDATA%\Polylode`。

## 从源代码构建

需要 Windows 与 Python 3.14。要打包程序，还需要 Visual Studio 的 C++ 编译器与 .NET 10 运行时。

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m polylode.extractor                # 直接从源代码运行
.venv\Scripts\python -m pytest tests                      # 测试
.venv\Scripts\python build.py --dotnet <dotnet 文件夹>    # dist\Polylode\Polylode.exe，完成后自我检查
```

`build.py` 会替换 `dist\Polylode`。打包版还需要 Unreal Engine 读取器，请先用 [`tools/wuwa_cli`](../../tools/wuwa_cli/README.md) 构建。

> [!WARNING]
> 如果 `silverpalace-keys.json` 在 `build.py` 旁边，构建会把它以明文放进成品。这样的成品不要交给任何人。

开发在 `dev` 进行；推送到 `main` 会构建并发布新版本。

| 文档（繁体中文） | 内容 |
|---|---|
| [docs/architecture.md](../architecture.md) | 程序的组成 |
| [docs/tools.md](../tools.md) | 命令行、文件夹、构建与检查，以及其他文档的索引 |
| [docs/TODO.md](../TODO.md) | 还没做完的事 |

## 许可与内容

Polylode 采用 GNU LGPL 2.1（[LICENSE](../../LICENSE)）；附带的 AnimeStudio 采用 MIT
（[tools/AnimeStudio/LICENSE](../../tools/AnimeStudio/LICENSE)）。它转换的是你自己电脑上的文件，除非你自己分享，否则不会离开电脑。请只用于你拥有的游戏，并遵守游戏的条款。截图里的模型转换自作者自己的安装。
