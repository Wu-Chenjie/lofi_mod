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
        private readonly Func<bool> _receiveVideo;
        private readonly Action<CameraFrame> _onCameraFrame;
        private readonly Action<bool> _onConnection;
        private readonly Action<Uri> _onInitialConnectFailure;
        private readonly CancellationTokenSource _stop = new CancellationTokenSource();
        private Task? _worker;

        public WsClient(
            ManualLogSource log,
            Func<string> url,
            Func<float> reconnectSeconds,
            Action<ServerMessage> onMessage,
            Func<bool> receiveVideo,
            Action<CameraFrame> onCameraFrame,
            Action<bool> onConnection,
            Action<Uri> onInitialConnectFailure)
        {
            _log = log;
            _url = url;
            _reconnectSeconds = reconnectSeconds;
            _onMessage = onMessage;
            _receiveVideo = receiveVideo;
            _onCameraFrame = onCameraFrame;
            _onConnection = onConnection;
            _onInitialConnectFailure = onInitialConnectFailure;
        }

        public void Start()
        {
            if (_worker != null) return;
            var token = _stop.Token;
            _worker = Task.Run(() => RunAsync(token));
        }

        private async Task RunAsync(CancellationToken token)
        {
            var firstAttempt = true;
            while (!token.IsCancellationRequested)
            {
                using (var socket = new ClientWebSocket())
                {
                    Uri? launchEndpoint = null;
                    socket.Options.KeepAliveInterval = TimeSpan.FromSeconds(10);
                    try
                    {
                        var endpoint = new Uri(_url());
                        if (firstAttempt) launchEndpoint = endpoint;
                        await socket.ConnectAsync(endpoint, token).ConfigureAwait(false);
                        launchEndpoint = null;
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
                        if (launchEndpoint != null && !token.IsCancellationRequested)
                            _onInitialConnectFailure(launchEndpoint);
                    }
                    finally
                    {
                        firstAttempt = false;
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
            var chunk = new ArraySegment<byte>(new byte[8192]);
            using var message = new MemoryStream();
            while (socket.State == WebSocketState.Open && !token.IsCancellationRequested)
            {
                message.SetLength(0);
                WebSocketReceiveResult result;
                do
                {
                    result = await socket.ReceiveAsync(chunk, token).ConfigureAwait(false);
                    if (result.MessageType == WebSocketMessageType.Close)
                    {
                        await socket.CloseOutputAsync(WebSocketCloseStatus.NormalClosure, "bye", token).ConfigureAwait(false);
                        return;
                    }
                    if (message.Length + result.Count > 2 * 1024 * 1024)
                        throw new InvalidDataException("服务端消息超过 2 MiB");
                    message.Write(chunk.Array!, 0, result.Count);
                } while (!result.EndOfMessage);

                if (result.MessageType == WebSocketMessageType.Binary)
                {
                    if (_receiveVideo() && CameraFrame.Parse(message.GetBuffer().AsSpan(0, (int)message.Length)) is CameraFrame frame)
                        _onCameraFrame(frame);
                }
                else
                {
                    var json = Encoding.UTF8.GetString(message.GetBuffer(), 0, (int)message.Length);
                    var parsed = JsonUtility.FromJson<ServerMessage>(json);
                    if (parsed != null)
                        _onMessage(parsed);
                }
            }
        }

        public void Dispose()
        {
            _stop.Cancel();
            if (_worker == null)
                _stop.Dispose();
            else
                _ = _worker.ContinueWith(_ => _stop.Dispose(), TaskScheduler.Default);
        }
    }
}
