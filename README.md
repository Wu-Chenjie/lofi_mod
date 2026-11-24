# 聪音摸鱼提醒系统 V2

一个全程本地运行的“视觉检测端 + BepInEx Mod”项目。检测端固定管理两路摄像头，批量执行 Detect/Pose 推理；Mod 通过本机 WebSocket 接收事件，并在玩手机或趴桌时优先调用聪音的原生点击反应。

## 一键部署

在 Git Bash、WSL、Linux 或 macOS Shell 中执行：

```bash
chmod +x deploy.sh
./deploy.sh "/d/SteamLibrary/steamapps/common/你的游戏目录"
```

也可以设置环境变量后直接运行：

```bash
GAME_ROOT="/d/SteamLibrary/steamapps/common/你的游戏目录" ./deploy.sh
```

脚本会创建 Python 虚拟环境、安装检测依赖、验证 BepInEx/Unity 程序集、编译 Mod 并部署到游戏插件目录。可用 `./deploy.sh --help` 查看全部选项。

## V2 已实现

- 玩手机：同一路画面内生成强/弱手机证据，双层时间窗共享锁存与冷却
- 趴桌：人体躯干横向姿态 + 时间窗投票
- 离席：持续无人判定
- 久坐：独立阈值提醒，以及默认 50 分钟专注 / 10 分钟休息循环
- 每类行为防重复触发、全局静音控制、运行时阈值/开关控制
- 固定双摄像头独立重连/重启、5 Hz 批量推理、关键点预览、可选事件前后录像
- WebSocket 心跳（含摄像头健康状态）、多客户端、Mod 自动重连
- Windows 托盘控制预览、单路摄像头重启、日志目录和退出；关闭预览不会停止检测
- Mod 顶部多宫格视频通话画面、状态/提醒、内置双音提示和自定义音频
- `phone`/`lying` 使用聪音原生点击反馈；游戏状态不接受时自动回落到现有音频

## 1. Windows 检测端

推荐 **Python 3.11 或 3.12**。当前 PyTorch/Ultralytics 对刚发布的 Python 版本经常有滞后，不建议用 3.13。

```powershell
cd 路径\lofi_mod
.\scripts\setup_detector.ps1
```

如果使用 NVIDIA GPU，先按 [PyTorch 官方安装器](https://pytorch.org/get-started/locally/) 给出的命令在 `detector/.venv` 中安装匹配驱动的 CUDA 版 PyTorch，再安装其余依赖。CPU 版无需额外操作。

把 DJI Osmo Action 切到网络摄像头/UVC 模式。先找摄像头序号：

```powershell
.\detector\.venv\Scripts\python.exe .\detector\main.py --list-cameras
```

检测参数保存在 [detector/config.yaml](./detector/config.yaml)。在 Windows 上按下节部署 Mod 后，直接从 Steam 启动游戏即可。要单独运行检测端，可用：

```powershell
.\scripts\run_detector.ps1
# 无预览窗口：.\scripts\run_detector.ps1 -NoPreview
```

首次启动会由 Ultralytics 下载 `yolo11s.pt` 和 `yolov8n-pose.pt`。Detect 使用 832 输入和 0.20 置信度，Pose 使用 640 输入和 0.35 置信度；CUDA 自动使用 FP16，CPU 使用 FP32。摄像头采集配置保持每路 30 FPS，Detect/Pose 推理仍按每路 5 Hz 独立调度。

`camera.indexes` 默认固定为 0 和 1，启动时错开 1.5 秒。运行中不会周期扫描 0…9；`--list-cameras` 只用于手工发现序号。断开的设备会独立重连，不会阻塞另一画面：

```yaml
camera:
  indexes: [0, 1]
  startup_stagger_sec: 1.5
```

检测端默认隐藏桌面预览，并常驻系统托盘。托盘可显示/隐藏预览、分别重启 CAMERA 0/1、打开 `detector/logs` 或退出。点击预览标题栏的 X 只隐藏窗口；WebSocket、摄像头采集、推理、录像缓冲和游戏内视频仍继续运行。托盘“显示预览”会在下一帧重新创建窗口；预览中的 Q/Esc 会退出检测端。

常调参数：

| 配置 | 默认 | 作用 |
|---|---:|---|
| `behavior.phone_sec` | 10 秒 | 强证据快速窗口 |
| `behavior.phone_strong_vote_ratio` | 0.70 | 强证据窗口命中比例 |
| `behavior.phone_weak_sec` | 18 秒 | 弱证据稳健窗口 |
| `behavior.phone_weak_vote_ratio` | 0.80 | 弱证据窗口命中比例 |
| `behavior.phone_overlap_sec` | 2 秒 | 手机框重叠快速窗口 |
| `behavior.phone_overlap_vote_ratio` | 0.80 | 重叠窗口命中比例 |
| `behavior.phone_overlap_area_ratio` | 0.35 | 手机框落在主体内的最小面积比例 |
| `behavior.phone_overlap_upper_body_ratio` | 0.80 | 手机中心可位于主体顶部的最大高度比例 |
| `behavior.lying_sec` | 20 秒 | 趴桌持续多久提醒 |
| `behavior.away_sec` | 300 秒 | 离席多久提醒 |
| `model.target_fps` | 5 fps | 每路推理目标频率 |
| `behavior.cooldown_sec` | 60 秒 | 重复提醒冷却 |
| `pomodoro.focus_minutes` | 50 分钟 | 专注阶段长度 |
| `pomodoro.rest_minutes` | 10 分钟 | 休息阶段长度 |
| `video_stream.fps` | 24 fps | 每路游戏内视频通话画面的目标帧率 |
| `video_stream.max_width` | 640 px | 每路推送画面的最大宽度 |
| `video_stream.jpeg_quality` | 72 | JPEG 清晰度和带宽平衡 |

手机重叠快速通道默认 2 秒、80% 投票：手机框至少 35% 落在主人体内，且手机中心位于主体顶部 80% 的区域；它不依赖 Pose 关键点。原有强证据 10 秒窗口和弱证据 18 秒窗口保持不变；三个通道共享同一个锁存状态和 60 秒冷却。强证据要求手机属于主体、靠近有效手腕并且检测到低头；弱证据覆盖手腕或头部关键点不可靠时，手机持续位于主体上半身/脸部附近的情况。证据必须在单路画面内成立，桌面上与主体无关的手机不会跨镜头拼成命中。预览会显示 `person/phone/wrist/head_down`、`phone_overlap`、重叠比例、`strong/weak/lying`、画面年龄、模型频率，以及 `O/S/W` 三个窗口的累计秒数、当前/要求投票比例和锁存状态。录制默认关闭；启用后事件前后短片写入 `detector/clips`。

## 2. 安装 Mod

Mod 2.1.0 已在 Windows 版《Chill with You: Lo-Fi Story》1.18.1（Steam Build `26586283`）上验证。该构建使用 Unity `2022.3.62f2`，实测加载器为 BepInEx `5.4.23.4` x64。进入房间后，可在 `BepInEx/LogOutput.log` 中核对 Mod、游戏和 Unity 的版本，以及游戏是否接受了原生点击提醒。

当前工程针对 **Unity Mono + BepInEx 5 x64**。先把 BepInEx 5 解压到游戏根目录，启动游戏一次，确认生成 `BepInEx/LogOutput.log`。然后：

```powershell
.\scripts\build_and_deploy_mod.ps1 -GameRoot "D:\SteamLibrary\steamapps\common\你的游戏目录"
```

从 Steam 启动游戏后，Mod 会先连接已有的检测端。如果首次连接本机失败，Mod 2.2 会在后台启动检测端。退出游戏时，这次随游戏启动的检测端会释放摄像头并退出；手动启动的检测端由托盘控制。部署脚本将检测端目录写入插件旁的 `detector-path.txt`。移动检测端后请重新部署，或更新这个文件中的绝对路径。

进入房间后，顶部会按当前摄像头数量排列视频画面，状态和提醒显示在视频区域下方。可在以下文件的 `[连接]` 中设置 `AutoStartDetector = false` 关闭自动启动。

```text
BepInEx/config/com.lofi.congyin-reminder.cfg
```

把自有的 `.ogg`/`.wav` 文件放进：

```text
BepInEx/plugins/CongyinReminder/audio/
```

默认文件名是 `phone.ogg`、`lying.ogg`、`away.ogg`、`sit_too_long.ogg`，也可在配置中指定绝对路径。未提供音频时会使用内置双音提示，并继续显示文字提醒。

`[视频通话]` 中可调整 `Enabled`、`CameraHeight` 和 `Mirror`。这些可交互摄像头窗口是游戏内 overlay，不会创建或要求打开桌面摄像头预览；检测端的桌面预览仍由托盘独立控制。

按住每个窗口顶部的 `LIVE · CAMERA` 标题栏可独立拖动，拖动可见的右下角手柄可独立缩放。完整窗口始终保持 16:9，屏幕足够大时视频内容高度不会小于 100 px，位置和尺寸都会限制在屏幕内。Camera 0/1 分别保存各自的位置和尺寸，状态只在本次游戏会话内有效，不写入配置文件。标题例如 `● LIVE · CAMERA 0 · 23.7 FPS`；该数值是此路成功解码 JPEG 的实测接收率，不是硬编码的 24.0。F8 测试提醒和 F9 布局重置默认不轮询；只有显式设置 `[调试] EnableHotkeys = true` 后才启用。F9 重置会同时清除每路窗口的位置和尺寸覆盖，恢复自动布局。

## 3. 聪音原生点击反馈

`phone` 和 `lying` 会先显示文字，再尝试调用 `Bulbul.FacilityClickHeroine.ReactionReady(Click)`，复用游戏点击聪音时的完整反应链。调用器按名称精确要求参数枚举存在 `Click` 成员，不会把任意底层值为 `0` 的别名当作点击反应。`away` 和 `sit_too_long` 继续显示文字并走现有声音路径。类型、场景实例、方法或 `Click` 枚举成员不可用、游戏状态拒绝反应、或者反射异常时，会自动回退到原有动画/语音/自定义音频/双音提示；不会强行切换游戏状态机。失败日志按相同原因每 30 秒最多记录一次。

## 4. 协议与控制

服务只监听 `ws://127.0.0.1:8765`。事件格式与计划书一致。检测端还接受：

```json
{"type":"mute","minutes":30}
{"type":"config","thresholds":{"phone_sec":15},"enabled":["phone","lying","away","sit_too_long"]}
{"type":"ping"}
```

心跳包含 `camera_ready`；摄像头断开、读取超时或重连期间，Mod 会显示“检测离线”，不会只因 WebSocket 进程仍存活而误报在线。

视频帧复用同一 WebSocket 的二进制消息，不另开端口。每帧由 15 字节小端头部（`CGRF`、版本、摄像头序号、毫秒时间戳）和 JPEG 数据组成；默认每路最大宽度 640 px、JPEG 质量 72、目标 24 FPS，只在有客户端连接时编码。

检测端为每路摄像头只保留一张待发的最新帧，Mod 也只保留每路待显示的最新帧；编码或传输暂时变慢时会丢弃旧帧，不会排队追帧或累积历史延迟。WebSocket 对发送超时或失败的慢客户端会单独移除，避免它持续拖住其他客户端。如果双路视频的 CPU 或带宽开销过高，只将 `video_stream.fps` 降为 15 或 5；保持 `model.target_fps` 为 5，不要为补偿视频帧率而提高推理频率。

可用 `detector/test_ws_control.py phone` 验证 WS 控制链路。若需要游戏内 F8 假事件，先临时启用 `[调试] EnableHotkeys`，验收后恢复为 `false`。

## 5. 测试

核心状态机不依赖 YOLO，可直接运行：

```powershell
$env:PYTHONPATH="detector"
python -m unittest discover -s detector/tests -v
dotnet test CongyinReminderMod.Tests/CongyinReminderMod.Tests.csproj -v minimal
```

手工验收：先用托盘显示/关闭/恢复预览并分别重启两路摄像头，确认另一画面和游戏视频不中断；再确认 `phone`/`lying` 走原生反应而 `away`/`sit_too_long` 仍有提示音。胸口/脸前持手机做 10 次独立试验，至少 8 次在 20 秒内触发；正常坐姿连续 20 分钟应为 0 次玩手机误报。最后在双摄像头、预览隐藏、游戏与 Mod 同时运行时测试外接键盘 30 分钟。

若键盘仍需重新插拔，用鼠标和托盘依次记录首次稳定复现的组合：仅 CAMERA 0、仅 CAMERA 1、双路且预览隐藏、双路且预览显示、双路隐藏加游戏/Mod。该矩阵用于区分摄像头驱动、物理接口和软件组合，不应在没有稳定复现前宣称根因。

## 部署回滚

两个部署脚本都会在覆盖前创建 `BepInEx/backups/CongyinReminder/<时间戳>/`，并在存在时备份已安装 DLL 和 `BepInEx/config/com.lofi.congyin-reminder.cfg`。备份必须位于 `BepInEx/plugins` 之外，避免 BepInEx 把旧 DLL 递归扫描为重复插件；若检测到旧版 `BepInEx/plugins/CongyinReminder/backups/`，部署脚本会先将整个目录保留式迁移为 `BepInEx/backups/CongyinReminder/migrated-from-plugins-<时间戳>/`，迁移失败则停止部署。回滚时退出游戏，把对应时间戳中的 DLL/配置复制回原位置。若新 Detect 模型不兼容，可在 YAML 中把 `model.detect` 临时改回 `yolov8n.pt`；其余拆分参数仍可保留。

## 已知边界

- 原生反应桥依赖当前游戏版本仍存在 `Bulbul.FacilityClickHeroine.ReactionReady(enum)`，且参数枚举包含名为 `Click` 的成员；签名或成员名变化时会安全回退并记录日志。
- 趴桌是基于 COCO 姿态的启发式识别。固定工位通常够用，侧身、遮挡严重的场景可能需要后续自采数据微调。
- 本仓库不包含模型权重、游戏音频或游戏程序集。
