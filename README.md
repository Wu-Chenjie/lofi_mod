# 聪音摸鱼提醒系统 V2

一个全程本地运行的“视觉检测端 + BepInEx Mod”项目。检测端使用 Ultralytics YOLO 的 COCO 检测/姿态模型识别行为，Mod 通过本地 WebSocket 收到事件后显示角标、播放提示音，并可调用游戏内语音和 Animator。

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

- 玩手机：手机靠近手腕 + 低头姿态 + 时间窗投票，减少桌面手机误报
- 趴桌：人体躯干横向姿态 + 时间窗投票
- 离席：持续无人判定
- 久坐：独立阈值提醒，以及默认 50 分钟专注 / 10 分钟休息循环
- 每类行为防重复触发、全局静音控制、运行时阈值/开关控制
- 摄像头断线重连、抽帧推理、关键点预览、可选事件前后录像
- WebSocket 心跳（含摄像头健康状态）、多客户端、Mod 自动重连
- 自动发现全部摄像头，多路画面聚合判定，运行中接入的新摄像头会自动加入
- Mod 顶部多宫格视频通话画面、状态/提醒、内置双音提示、自定义音频、F8 假事件测试
- 配置驱动的游戏语音反射调用和 Animator Trigger；失败自动回落到自定义音频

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

修改 [detector/config.yaml](./detector/config.yaml)，再启动：

```powershell
.\scripts\run_detector.ps1
# 无预览窗口：.\scripts\run_detector.ps1 -NoPreview
```

首次启动会由 Ultralytics 下载 `yolov8n.pt` 和 `yolov8n-pose.pt`。按 `Q` 或 `Esc` 退出预览。

`camera.indexes` 默认留空，此时每隔 10 秒扫描并接入 `0..probe_limit-1` 中的所有摄像头；断开的设备会独立重连，不会阻塞其他画面。若只想使用指定设备，可填写：

```yaml
camera:
  indexes: [0, 2]
```

常调参数：

| 配置 | 默认 | 作用 |
|---|---:|---|
| `behavior.phone_sec` | 10 秒 | 玩手机持续多久提醒 |
| `behavior.lying_sec` | 20 秒 | 趴桌持续多久提醒 |
| `behavior.away_sec` | 300 秒 | 离席多久提醒 |
| `behavior.vote_ratio` | 0.7 | 时间窗内命中比例 |
| `behavior.cooldown_sec` | 60 秒 | 重复提醒冷却 |
| `pomodoro.focus_minutes` | 50 分钟 | 专注阶段长度 |
| `pomodoro.rest_minutes` | 10 分钟 | 休息阶段长度 |
| `video_stream.fps` | 5 fps | 游戏内视频通话画面帧率 |
| `video_stream.max_width` | 640 px | 每路推送画面的最大宽度 |
| `video_stream.jpeg_quality` | 72 | JPEG 清晰度和带宽平衡 |

镜头视角差异较大时，先观察预览顶部的 `phone/head_down/lying` 标志，再调整三个比例参数。录制训练素材是可选项；将 `recording.enabled` 设为 `true` 后，事件前后短片会写入 `detector/clips`。

## 2. 安装 Mod

当前工程针对 **Unity Mono + BepInEx 5 x64**。先把 BepInEx 5 解压到游戏根目录，启动游戏一次，确认生成 `BepInEx/LogOutput.log`。然后：

```powershell
.\scripts\build_and_deploy_mod.ps1 -GameRoot "D:\SteamLibrary\steamapps\common\你的游戏目录"
```

启动游戏。顶部会按当前摄像头数量自动排列视频通话画面，状态和提醒显示在视频区域下方；按 `F8` 即使不启动摄像头也能测试角标和提示音。Mod 配置位于：

```text
BepInEx/config/com.lofi.congyin-reminder.cfg
```

把自有的 `.ogg`/`.wav` 文件放进：

```text
BepInEx/plugins/CongyinReminder/audio/
```

默认文件名是 `phone.ogg`、`lying.ogg`、`away.ogg`、`sit_too_long.ogg`，也可在配置中指定绝对路径。未提供音频时会使用内置双音提示，并继续显示文字提醒。

`[视频通话]` 中可调整 `Enabled`、`CameraHeight` 和 `Mirror`。按住每个窗口顶部的 `LIVE · CAMERA` 标题栏即可独立拖动，窗口不会移出屏幕；默认按 `F9` 恢复自动排列。多路 YOLO 推理的负载会随摄像头数量增长；性能不足时可提高 `model.infer_every_n_frames`，视频画面仍按独立的 `video_stream.fps` 推送。

## 3. 接通聪音原生语音和表情

这一部分必须依据你本机版本的 `Assembly-CSharp.dll` 和场景对象来填，项目不会分发游戏资源。

用 ILSpy/dnSpyEx 搜索游戏的语音播放方法后，在 Mod 配置的 `[游戏语音桥]` 填：

- `TypeName`：类型全名或唯一类名
- `MethodName`：零参数方法，或仅接收一个字符串 cue/id 的方法
- `PhoneCue` 等：本机语音资源的 cue/id

在 Unity Explorer 中找到聪音对象及其 `Animator` 后，在 `[动画桥]` 填：

- `GameObject`：场景对象名/路径
- `PhoneTrigger`、`LyingTrigger`、`AwayTrigger`、`SitTooLongTrigger`：现有 Animator Trigger 参数

桥接失败只写警告日志，不会中断角标和自定义音频。版本更新后的适配集中在 [GameApiBridge.cs](./CongyinReminderMod/GameApiBridge.cs)。

## 4. 协议与控制

服务只监听 `ws://127.0.0.1:8765`。事件格式与计划书一致。检测端还接受：

```json
{"type":"mute","minutes":30}
{"type":"config","thresholds":{"phone_sec":15},"enabled":["phone","lying","away","sit_too_long"]}
{"type":"ping"}
```

心跳包含 `camera_ready`；摄像头断开、读取超时或重连期间，Mod 会显示“检测离线”，不会只因 WebSocket 进程仍存活而误报在线。

视频帧复用同一 WebSocket 的二进制消息，不另开端口。每帧由 15 字节小端头部（`CGRF`、版本、摄像头序号、毫秒时间戳）和 JPEG 数据组成；默认缩放到 640px、5fps，只在有客户端连接时编码。

可用 `detector/test_ws_control.py phone` 验证 WS 控制链路。游戏内事件注入使用 `F8`，不依赖检测端。

## 5. 测试

核心状态机不依赖 YOLO，可直接运行：

```powershell
$env:PYTHONPATH="detector"
python -m unittest discover -s detector/tests -v
```

完整验收建议依次做：F8 Mod 假事件 → WS 在线状态 → 摄像头预览标志 → 把阈值临时调到 3 秒做四类行为 → 恢复正式阈值连续运行一小时观察误提醒。

## 已知边界

- 没有实际游戏程序集时，无法预填聪音语音类名、cue 和 Animator 参数；反射桥已完整提供，需按本机游戏版本配置。
- 趴桌是基于 COCO 姿态的启发式识别。固定工位通常够用，侧身、遮挡严重的场景可能需要后续自采数据微调。
- 本仓库不包含模型权重、游戏音频或游戏程序集。
