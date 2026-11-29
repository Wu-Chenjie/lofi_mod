using System;
using System.Diagnostics;
using System.IO;
using BepInEx.Logging;

namespace CongyinReminderMod
{
    internal sealed class GameDetectorSession : IDisposable
    {
        private readonly ManualLogSource _log;
        private readonly string _pathFile;
        private readonly object _gate = new object();
        private Process? _child;
        private bool _closed;

        public GameDetectorSession(ManualLogSource log, string pluginDirectory)
        {
            _log = log;
            _pathFile = Path.Combine(pluginDirectory, "detector-path.txt");
        }

        public void StartIfLocal(Uri endpoint)
        {
            if (!endpoint.IsLoopback || endpoint.Scheme != "ws") return;
            lock (_gate)
            {
                if (_closed || _child != null) return;
                try
                {
                    var directory = File.ReadAllText(_pathFile).Trim();
                    var python = Path.Combine(directory, ".venv", "Scripts", "python.exe");
                    if (!Path.IsPathRooted(directory) || !File.Exists(python) ||
                        !File.Exists(Path.Combine(directory, "main.py")) ||
                        !File.Exists(Path.Combine(directory, "config.yaml")))
                        throw new DirectoryNotFoundException(directory);

                    _child = Process.Start(new ProcessStartInfo
                    {
                        FileName = python,
                        WorkingDirectory = directory,
                        Arguments = $"main.py --game-port {endpoint.Port}",
                        UseShellExecute = false,
                        CreateNoWindow = true,
                        RedirectStandardInput = true
                    });
                    _log.LogInfo("已随游戏启动检测端");
                }
                catch (Exception error)
                {
                    _log.LogWarning($"检测端自动启动失败，请检查 {_pathFile}：{error.Message}");
                }
            }
        }

        public void Dispose()
        {
            lock (_gate)
            {
                _closed = true;
                if (_child == null) return;
                try
                {
                    // EOF also reaches the detector if the game process terminates unexpectedly.
                    _child.StandardInput.Close();
                }
                finally
                {
                    _child.Dispose();
                    _child = null;
                }
            }
        }
    }
}
