using System;
using System.IO;
using System.Net.WebSockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using BepInEx.Logging;
using UnityEngine;

namespace CongyinReminderMod
{
    internal sealed class WsClient : IDisposable
    {
        private readonly ManualLogSource _log;
        private readonly Func<string> _url;
        private readonly Func<float> _reconnectSeconds;
        private readonly Action<ServerMessage> _onMessage;
        private readonly Action<CameraFrame> _onCameraFrame;
        private readonly Action<bool> _onConnection;
        private readonly CancellationTokenSource _stop = new CancellationTokenSource();
        private Task? _worker;

        public WsClient(
            ManualLogSource log,
            Func<string> url,
            Func<float> reconnectSeconds,
            Action<ServerMessage> onMessage,
            Action<CameraFrame> onCameraFrame,
            Action<bool> onConnection)
        {
            _log = log;
            _url = url;
            _reconnectSeconds = reconnectSeconds;
            _onMessage = onMessage;
            _onCameraFrame = onCameraFrame;
            _onConnection = onConnection;
        }

        public void Start()
        {
            if (_worker == null)
                _worker = Task.Run(() => RunAsync(_stop.Token));
        }

        private async Task RunAsync(CancellationToken token)
        {
            while (!token.IsCancellationRequested)
            {
                using (var socket = new ClientWebSocket())
                {
                    socket.Options.KeepAliveInterval = TimeSpan.FromSeconds(10);
                    try
                    {
                        await socket.ConnectAsync(new Uri(_url()), token).ConfigureAwait(false);
                        _onConnection(true);
                        _log.LogInfo("已连接聪音检测端");
                        await ReceiveLoopAsync(socket, token).ConfigureAwait(false);
                    }
                    catch (OperationCanceledException) when (token.IsCancellationRequested)
                    {
                        return;
                    }
                    catch (Exception exception)
                    {
                        _log.LogWarning("检测端连接中断: " + exception.Message);
                    }
                    finally
                    {
                        _onConnection(false);
                    }
                }

                try
                {
                    var delay = TimeSpan.FromSeconds(Math.Max(0.5f, _reconnectSeconds()));
                    await Task.Delay(delay, token).ConfigureAwait(false);
                }
                catch (OperationCanceledException)
                {
                    return;
                }
            }
        }

        private async Task ReceiveLoopAsync(ClientWebSocket socket, CancellationToken token)
        {
            var buffer = new byte[8192];
            while (socket.State == WebSocketState.Open && !token.IsCancellationRequested)
            {
                using (var message = new MemoryStream())
                {
                    WebSocketReceiveResult result;
                    do
                    {
                        result = await socket.ReceiveAsync(new ArraySegment<byte>(buffer), token).ConfigureAwait(false);
                        if (result.MessageType == WebSocketMessageType.Close)
                        {
                            await socket.CloseOutputAsync(WebSocketCloseStatus.NormalClosure, "bye", token).ConfigureAwait(false);
                            return;
                        }
                        message.Write(buffer, 0, result.Count);
                        if (message.Length > 2 * 1024 * 1024)
                            throw new InvalidDataException("服务端消息超过 2 MiB");
                    } while (!result.EndOfMessage);

                    var payload = message.ToArray();
                    if (result.MessageType == WebSocketMessageType.Binary)
                    {
                        var frame = ParseCameraFrame(payload);
                        if (frame != null)
                            _onCameraFrame(frame);
                        continue;
                    }

                    var json = Encoding.UTF8.GetString(payload);
                    var parsed = JsonUtility.FromJson<ServerMessage>(json);
                    if (parsed != null)
                        _onMessage(parsed);
                }
            }
        }

        private static CameraFrame? ParseCameraFrame(byte[] payload)
        {
            const int headerSize = 15;
            if (payload.Length <= headerSize
                || payload[0] != (byte)'C'
                || payload[1] != (byte)'G'
                || payload[2] != (byte)'R'
                || payload[3] != (byte)'F'
                || payload[4] != 1)
                return null;
            var cameraIndex = BitConverter.ToUInt16(payload, 5);
            var timestampMs = BitConverter.ToInt64(payload, 7);
            var jpeg = new byte[payload.Length - headerSize];
            Buffer.BlockCopy(payload, headerSize, jpeg, 0, jpeg.Length);
            return new CameraFrame(cameraIndex, timestampMs, jpeg);
        }

        public void Dispose()
        {
            _stop.Cancel();
            _stop.Dispose();
        }
    }
}
