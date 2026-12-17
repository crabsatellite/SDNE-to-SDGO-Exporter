# SDNE to SDGO Unit Pack Exporter

在本机读取用户自行准备的 SD2（SD Gundam Next Evolution）客户端中的未加密资源，将其转换为兼容 [SDGO-Mod-Framework](https://github.com/crabsatellite/SDGO-Mod-Framework)（及 `SDGO Mod Manager`「机体导入」面板）的一代 `.sdunit.zip` 机体包或批量导入包。

万代南梦宫韩国曾在 SD2 运营期间通过官网向玩家提供 PC 客户端下载。工具直接解析客户端中原本未加密的资源，读取过程无需解密或绕过访问保护。 [当年的客户端下载公告](https://www.inven.co.kr/webzine/news/?news=135201&site=marvel)

## 准备与环境要求

1. **Python 环境**：Python 3.11+、`numpy`、`Pillow`
2. **三个本机输入目录**（均由用户自行准备）：
   - `<path/to/sdne-client>`：SD2 客户端根目录（内含 `Assets/Asset*` 中的未加密资源）
   - `<path/to/sdgo-client>`：兼容的一代客户端目录（内含 `GPackData.zpk`，用于一代骨架/基础动作参照与依赖闭环自检）
   - `<path/to/SDGO-Mod-Framework>`：`SDGO-Mod-Framework` **`v1.16.89` 或更高版本**仓库检出目录（提供 `sdgo.unit-project` v2 校验、武器音效/特效编解码、`.mod` 动作音效校验与图标渲染接口；版本低于 `1.16.89` 将直接拒绝导出，无降级回退）
3. **输出目录**：选择一个尚不存在、且位于本仓库与上述输入目录之外的新路径 `<path/to/output-dir>`。

```powershell
python -m pip install -r requirements.txt
```

## 第一步：从 SD2 客户端直接抽出 `.sdunit.zip` 机体包（免数据库）

`units` 子命令无需连接 SQL Server，按需生成可直接提交给 `SDGO Mod Manager`「机体导入」面板的 `<UnitID>_<family_key>.sdunit.zip`：

- 通过 `--select` 按 `family_key`（如 `sd2_rx78_2`、`sd2_blue_destiny_1`、`sd2_sword_strike`）或机体编号（`27300..27397`）指定导出，可重复传递多个；
- 省略 `--select` 时导出清单收录的全部 80 个机体族（98 个形态）。

```powershell
python -B -m sdne_export units `
  --source-client "<path/to/sdne-client>" `
  --target-client "<path/to/sdgo-client>" `
  --framework "<path/to/SDGO-Mod-Framework>" `
  --select sd2_rx78_2 --select sd2_blue_destiny_1 `
  --output "<path/to/sdne-units-out>"
```

每个 `.sdunit.zip` 使用指定一代客户端作为资源基线，导入前无需手工补表。
- 内置 `SDGO-Mod-Framework >= 1.16.89` 标准 `project.json`（`sdgo.unit-project` **`schema_version: 2`**，低于 `1.16.89` 的旧版管理器将直接拒绝导入）：预填全部 48 项机体服务端定义、23 项武器定义、机库根形态、`native-single-form-v1` / `native-linked-forms-v1` 变形类型、永久物品模板及商城「性能／使用」说明文字；
- 内置自动渲染好的商城与扭蛋 PNG 图标；
- 通过框架 `archive.inspect_upload` 校验资源引用、模型 `cmd=11` 音效槽和新装入的 `.zsd`（44.1 kHz 单声道非静音 PCM16 WAV）。保留的一代音效由配套客户端提供。缺少配套资源会使校验失败。

### 检查房间准备、胜利和攻击音效

单机体导出在 `export-report.json` 的 `presentation` 下列出每个形态的结果。批量导出在 `deliverables-receipt.json` 的 `sdunit_packages.presentation` 下提供同一份信息。已有的旧包不会自动更新。

- 房间准备保留一代参照的动作帧数和机械声触发点。能适配的双足骨架优先使用本形态的一代准备动作。特殊骨架使用兼容的准备或中立姿态。
- 胜利优先使用专用胜利动作。没有该动作时优先检查一代参照，再使用中立姿态。`states` 列出实际选择，`room_audio` 和 `win_audio` 列出触发帧与声音路径。
- 选定动作库的 `.vtransition` 提供时间，`.event` 提供声音绑定。保留多次触发和同帧的不同声音。发射与命中按武器槽区分。连射借用单发动作时保留原有射击次数。
- `unresolved_sound_cues` 列出缺少可靠时间的绑定。`attacks_without_model_audio` 列出没有模型播放事件的攻击入口。武器或技能也可能负责发声，需要在游戏内分别核对。

### 检查武器显示和粒子颜色

准备时，带有独立武器旋转轨迹的热能斧会按参照动作调整手部挂点。斧柄、斧身、刃托和发光刃口一并保留。额外攻击动作组只有在挂点能唯一对应武器槽时才使用该槽的声音和枪口。

机枪的闪光、弹道和命中各自读取对应粒子层的颜色，热能斧的挥击轨迹读取斧头的粒子层。机体装甲保留原始材质颜色，按一代光照计算环境色和高光，使用法线与高光贴图近似二代的表面细节。二代的延迟光照、动态环境反射和屏幕空间描边在一代中只能近似呈现。比较时应使用相近的地图光照，并分别检查待机、攻击和结算画面。

已有自定义预设的环境应先核对原有变形和技能依赖。一个仅含新机体的批量目录无法替代其他预设依赖的记录。

## 第二步：将 `.sdunit.zip` 导入一代客户端／服务端（`SDGO Mod Manager`）

1. 启动 **`SDGO Mod Manager.exe`（须 `v1.16.89` 或更高版本）**，进入左侧 **「机体导入」** 面板（旧版本管理器会直接拒绝导入 `schema_version: 2` `.sdunit.zip`）。
2. 展开顶部配置卡片，填写 **「配套客户端目录」** 与 **「WorldServer INI」**（仅生成离线客户端／服务端发布物时可留空 `WorldServer INI`，并在左下角 **「开发者选项」** 中指定原生定义快照目录），点击 **「保存位置设置」**。
3. 把 `<path/to/sdne-units-out>/<UnitID>_<family_key>.sdunit.zip` 拖入上传区，或点击 **「选择文件并解析」**：工具会自动识别 `sdgo.unit-project` 声明、形态配置、武器数值与展示图标。
4. *（可选预览）* 点击 **「保存草稿」** → **「准备测试预览环境」** → **「启动测试客户端试看」**，可在独立测试视图确认模型与图标效果。
5. 核对商城与扭蛋预览后，勾选 **「我已核对本版本生成的商城图标。」** 与 **「我已核对本版本生成的扭蛋图标。」**，点击 **「保存草稿」** → **「确认并导入」**：
   - 连库模式下直接写入数据库定义，之后可下载玩家客户端包，或在客户端打开 **「游戏功能 → 导入功能扩展包」** 安装，再进游戏商城／扭蛋配置上架或获取。
   - 离线模式下会更新工作区目录并开放 **「下载玩家客户端包」** 与 **「下载服务端计划」**。

如需向其他玩家分发导出包，请确认你有权分发包内的游戏资源。

## 进阶：批量整包生成与批量阵容应用（`batch` 子命令）

若需一次性生成涵盖全部 80 个机体族与协作技能锚点的 `SD2-Batch-Publication/`（连同每族独立的 `.sdunit.zip`），请使用 `batch` 子命令并提供本地测试库配置 `<path/to/WorldServer.ini>`：

```powershell
python -B -m sdne_export batch `
  --source-client "<path/to/sdne-client>" `
  --target-client "<path/to/sdgo-client>" `
  --framework "<path/to/SDGO-Mod-Framework>" `
  --server-ini "<path/to/WorldServer.ini>" `
  --output "<path/to/sdne-batch-out>"
```

生成的 `<path/to/sdne-batch-out>/SD2-Batch-Publication/` 可直接在 `SDGO Mod Manager` **「机体导入 → 批量阵容服务端应用（Beta）」** 中依次执行 **「1. 写入前检查」**、自行停止服务组、**「2. 写入服务端（需先停服）」** 与 **「3. 核对服务端数据」** 完成整包部署。

## 输入与合规边界

- 本仓库仅包含 Python 转换代码、兼容索引校验元数据（`sdne_export/profiles/` 中的文件尺寸/SHA-256 校验表与结构化槽位清单）、说明文档和自制合成测试。**仓库不包含任何第三方受版权保护的模型、贴图、动作、音频或游戏客户端文件。**
- 源文件读取器 `VerifiedAssetIndex` 仅接受兼容索引中登记的未加密资源格式：标准 `TRIPACK1` gzip 封装、`VBIN` 模型与动画、`.dds` 贴图、`.mp3`/`.wav` 音频、XML 材质清单及版本 0 明文数据表；不接触任何加密文件格式，也不包含任何逆向补丁或解密逻辑。
- 读取前会核验符号链接/重解析点、文件长度与 SHA-256，并对 `0xF9 0xF8` 加密表头、`MZ` 可执行程序及索引外文件显式拒绝。
- 目标一代客户端校验、打包与工作区导入流程全部委托给 `--framework` 指向的公开 `SDGO-Mod-Framework >= 1.16.89` 接口；导出器不内置旧协议或兼容回退代码，版本或闭环校验不通过时一律失败中止（Fail-Closed）。

## 自制样例验证

运行自制合成测试套件（不依赖真实游戏客户端）：

```powershell
python -B -m tests.smoke --framework "<path/to/SDGO-Mod-Framework>"
```

测试脚本会核验仓库边界、兼容索引、合成模型及贴图转换，并检查准备时长、机械声、胜利动作、重复事件、连发和武器槽隔离。
