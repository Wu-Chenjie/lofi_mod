#!/usr/bin/env bash

set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
DETECTOR_DIR="$ROOT_DIR/detector"
MOD_PROJECT="$ROOT_DIR/CongyinReminderMod/CongyinReminderMod.csproj"
CONFIGURATION="Release"
PYTHON_COMMAND="${PYTHON_BIN:-}"
GAME_ROOT="${GAME_ROOT:-}"

on_error() {
    local exit_code=$?
    printf '\n部署失败：第 %s 行命令执行失败（退出码 %s）。\n' "${BASH_LINENO[0]}" "$exit_code" >&2
    exit "$exit_code"
}
trap on_error ERR

usage() {
    cat <<'EOF'
用法：
  ./deploy.sh /path/to/game
  GAME_ROOT=/path/to/game ./deploy.sh

选项：
  --game-root PATH       游戏根目录
  --python EXECUTABLE    Python 3.11/3.12 可执行文件或路径
  --configuration NAME   Debug 或 Release（默认 Release）
  -h, --help             显示帮助

示例（Git Bash）：
  ./deploy.sh "/d/SteamLibrary/steamapps/common/你的游戏目录"
EOF
}

while (($# > 0)); do
    case "$1" in
        --game-root)
            [[ $# -ge 2 ]] || { printf '%s\n' '--game-root 缺少路径' >&2; exit 2; }
            GAME_ROOT="$2"
            shift 2
            ;;
        --python)
            [[ $# -ge 2 ]] || { printf '%s\n' '--python 缺少命令' >&2; exit 2; }
            PYTHON_COMMAND="$2"
            shift 2
            ;;
        --configuration)
            [[ $# -ge 2 ]] || { printf '%s\n' '--configuration 缺少值' >&2; exit 2; }
            CONFIGURATION="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --*)
            printf '未知选项：%s\n' "$1" >&2
            usage >&2
            exit 2
            ;;
        *)
            if [[ -n "$GAME_ROOT" ]]; then
                printf '多余参数：%s\n' "$1" >&2
                exit 2
            fi
            GAME_ROOT="$1"
            shift
            ;;
    esac
done

if [[ "$CONFIGURATION" != "Debug" && "$CONFIGURATION" != "Release" ]]; then
    printf '%s\n' '--configuration 只能是 Debug 或 Release' >&2
    exit 2
fi

if [[ -z "$GAME_ROOT" ]]; then
    printf '请输入游戏根目录：'
    IFS= read -r GAME_ROOT
fi
if [[ ! -d "$GAME_ROOT" ]]; then
    printf '游戏目录不存在：%s\n' "$GAME_ROOT" >&2
    exit 2
fi
GAME_ROOT="$(cd -- "$GAME_ROOT" && pwd -P)"

printf '\n[1/4] 检查 BepInEx 与游戏程序集\n'
BEPINEX_DIR="$GAME_ROOT/BepInEx"
if [[ ! -f "$BEPINEX_DIR/core/BepInEx.dll" ]]; then
    printf '未找到 %s。请先安装 BepInEx 5 x64 并启动游戏一次。\n' "$BEPINEX_DIR/core/BepInEx.dll" >&2
    exit 1
fi

MANAGED_DIR=""
shopt -s nullglob
data_dirs=("$GAME_ROOT"/*_Data)
shopt -u nullglob
for data_dir in "${data_dirs[@]}"; do
    candidate="$data_dir/Managed"
    if [[ -f "$candidate/UnityEngine.CoreModule.dll" ]]; then
        MANAGED_DIR="$candidate"
        break
    fi
done
if [[ -z "$MANAGED_DIR" ]]; then
    printf '%s\n' '未找到 *_Data/Managed；当前 Mod 只支持 Unity Mono + BepInEx 5。' >&2
    exit 1
fi

required_modules=(
    UnityEngine.dll
    UnityEngine.AnimationModule.dll
    UnityEngine.AudioModule.dll
    UnityEngine.IMGUIModule.dll
    UnityEngine.ImageConversionModule.dll
    UnityEngine.InputLegacyModule.dll
    UnityEngine.JSONSerializeModule.dll
    UnityEngine.TextRenderingModule.dll
    UnityEngine.UnityWebRequestModule.dll
    UnityEngine.UnityWebRequestAudioModule.dll
)
for module in "${required_modules[@]}"; do
    if [[ ! -f "$MANAGED_DIR/$module" ]]; then
        printf '游戏缺少 Mod 所需的 Unity 模块：%s\n' "$module" >&2
        exit 1
    fi
done

command -v dotnet >/dev/null 2>&1 || {
    printf '%s\n' '未找到 dotnet SDK，请安装 .NET SDK 后重试。' >&2
    exit 1
}

find_python() {
    local candidate executable py_version version_ok
    if [[ -n "$PYTHON_COMMAND" ]]; then
        command -v "$PYTHON_COMMAND" >/dev/null 2>&1 || {
            printf '找不到 Python：%s\n' "$PYTHON_COMMAND" >&2
            return 1
        }
        version_ok="$("$PYTHON_COMMAND" -c 'import sys; print(int((3, 11) <= sys.version_info[:2] < (3, 13)))')" || {
            printf '无法运行 Python：%s\n' "$PYTHON_COMMAND" >&2
            return 1
        }
        if [[ "$version_ok" != "1" ]]; then
            printf 'Python 必须是 3.11 或 3.12：%s\n' "$PYTHON_COMMAND" >&2
            return 1
        fi
        printf '%s\n' "$PYTHON_COMMAND"
        return 0
    fi
    for candidate in python3.12 python3.11 python3 python; do
        command -v "$candidate" >/dev/null 2>&1 || continue
        version_ok="$("$candidate" -c 'import sys; print(int((3, 11) <= sys.version_info[:2] < (3, 13)))')"
        if [[ "$version_ok" == "1" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    if command -v py >/dev/null 2>&1; then
        for py_version in -3.12 -3.11; do
            executable="$(py "$py_version" -c 'import sys; print(sys.executable)' 2>/dev/null)" || continue
            if command -v cygpath >/dev/null 2>&1; then
                executable="$(cygpath -u "$executable")"
            fi
            if [[ -x "$executable" ]]; then
                printf '%s\n' "$executable"
                return 0
            fi
        done
    fi
    printf '%s\n' '未找到 Python 3.11/3.12。请安装后重试，或使用 --python 指定。' >&2
    return 1
}

if ! PYTHON_COMMAND="$(trap - ERR; find_python)"; then
    exit 1
fi
PYTHON_VERSION="$("$PYTHON_COMMAND" -c 'import platform; print(platform.python_version())')"
printf '\n[2/4] 准备检测端环境（Python %s）\n' "$PYTHON_VERSION"

VENV_DIR="$DETECTOR_DIR/.venv"
if [[ ! -d "$VENV_DIR" ]]; then
    "$PYTHON_COMMAND" -m venv "$VENV_DIR"
fi
if [[ -x "$VENV_DIR/Scripts/python.exe" ]]; then
    VENV_PYTHON="$VENV_DIR/Scripts/python.exe"
else
    VENV_PYTHON="$VENV_DIR/bin/python"
fi
if [[ ! -x "$VENV_PYTHON" ]]; then
    printf '虚拟环境损坏，未找到 Python：%s\n' "$VENV_PYTHON" >&2
    exit 1
fi
"$VENV_PYTHON" -m pip install --upgrade pip
"$VENV_PYTHON" -m pip install -r "$DETECTOR_DIR/requirements.txt"

to_dotnet_path() {
    case "$(uname -s)" in
        MINGW*|MSYS*|CYGWIN*)
            if command -v cygpath >/dev/null 2>&1; then
                cygpath -w "$1"
                return
            fi
            ;;
    esac
    printf '%s\n' "$1"
}

DOTNET_PROJECT="$(to_dotnet_path "$MOD_PROJECT")"
DOTNET_BEPINEX_DIR="$(to_dotnet_path "$BEPINEX_DIR")"
DOTNET_MANAGED_DIR="$(to_dotnet_path "$MANAGED_DIR")"

printf '\n[3/4] 编译 Mod（%s）\n' "$CONFIGURATION"
dotnet build "$DOTNET_PROJECT" \
    -c "$CONFIGURATION" \
    "-p:BepInExDir=$DOTNET_BEPINEX_DIR" \
    "-p:GameManagedDir=$DOTNET_MANAGED_DIR"

MOD_DLL="$ROOT_DIR/CongyinReminderMod/bin/$CONFIGURATION/netstandard2.1/CongyinReminderMod.dll"
if [[ ! -f "$MOD_DLL" ]]; then
    printf '编译完成但未找到输出：%s\n' "$MOD_DLL" >&2
    exit 1
fi

printf '\n[4/4] 部署 Mod\n'
DESTINATION="$BEPINEX_DIR/plugins/CongyinReminder"
mkdir -p "$DESTINATION/audio"
timestamp="$(date +%Y%m%d-%H%M%S)"
BACKUP_ROOT="$BEPINEX_DIR/backups/CongyinReminder"
BACKUP_DIR="$BACKUP_ROOT/$timestamp"
LEGACY_BACKUP_DIR="$DESTINATION/backups"
CONFIG_FILE="$BEPINEX_DIR/config/com.lofi.congyin-reminder.cfg"
mkdir -p "$BACKUP_ROOT"
if [[ -d "$LEGACY_BACKUP_DIR" ]]; then
    LEGACY_MIGRATION_DIR="$BACKUP_ROOT/migrated-from-plugins-$timestamp"
    if [[ -e "$LEGACY_MIGRATION_DIR" ]]; then
        printf 'Legacy backup migration destination already exists: %s\n' "$LEGACY_MIGRATION_DIR" >&2
        exit 1
    fi
    mv -- "$LEGACY_BACKUP_DIR" "$LEGACY_MIGRATION_DIR"
    printf 'Moved legacy plugin backups to %s\n' "$LEGACY_MIGRATION_DIR"
fi
mkdir -p "$BACKUP_DIR"
if [[ -f "$DESTINATION/CongyinReminderMod.dll" ]]; then
    cp -f "$DESTINATION/CongyinReminderMod.dll" "$BACKUP_DIR/CongyinReminderMod.dll"
fi
if [[ -f "$CONFIG_FILE" ]]; then
    cp -f "$CONFIG_FILE" "$BACKUP_DIR/com.lofi.congyin-reminder.cfg"
fi
if [[ -f "$DESTINATION/detector-path.txt" ]]; then
    cp -f "$DESTINATION/detector-path.txt" "$BACKUP_DIR/"
fi
cp -f "$MOD_DLL" "$DESTINATION/CongyinReminderMod.dll"
if [[ -f "$VENV_DIR/Scripts/python.exe" ]]; then
    (cd "$DETECTOR_DIR" && PYTHONIOENCODING=utf-8 "$VENV_PYTHON" -c 'from pathlib import Path; print(Path.cwd())') > "$DESTINATION/detector-path.txt"
fi
cp -R "$ROOT_DIR/CongyinReminderMod/audio/." "$DESTINATION/audio/"

cat <<EOF

部署完成。

Mod：$DESTINATION/CongyinReminderMod.dll
部署前备份：$BACKUP_DIR
检测端：$VENV_PYTHON $DETECTOR_DIR/main.py

启动检测端：
  "$VENV_PYTHON" "$DETECTOR_DIR/main.py" --config "$DETECTOR_DIR/config.yaml"

随后启动游戏。F8/F9 调试热键默认关闭，可在 Mod 配置的 [调试] EnableHotkeys 中启用。
EOF
