using System;
using System.Buffers.Binary;

namespace CongyinReminderMod
{
    [Serializable]
    internal sealed class ServerMessage
    {
        public string type = string.Empty;
        public string @event = string.Empty;
        public string behavior = string.Empty;
        public float confidence;
        public float duration_sec;
        public string state = string.Empty;
        public long timestamp;
        public bool camera_ready;
        public int[] camera_indexes = Array.Empty<int>();

        public string Type { get => type; set => type = value; }
        public string Event { get => @event; set => @event = value; }
        public string Behavior { get => behavior; set => behavior = value; }
        public float Confidence { get => confidence; set => confidence = value; }
        public float DurationSec { get => duration_sec; set => duration_sec = value; }
        public string State { get => state; set => state = value; }
        public long Timestamp { get => timestamp; set => timestamp = value; }
        public bool CameraReady { get => camera_ready; set => camera_ready = value; }
        public int[] CameraIndexes
        {
            get => camera_indexes ?? Array.Empty<int>();
            set => camera_indexes = value ?? Array.Empty<int>();
        }
    }

    internal sealed class CameraFrame
    {
        public int CameraIndex { get; }
        public long TimestampMs { get; }
        public byte[] Jpeg { get; }

        public static CameraFrame? Parse(ReadOnlySpan<byte> payload)
        {
            const int headerSize = 15;
            if (payload.Length <= headerSize || payload[0] != 'C' || payload[1] != 'G'
                || payload[2] != 'R' || payload[3] != 'F' || payload[4] != 1)
                return null;

            return new CameraFrame(
                BinaryPrimitives.ReadUInt16LittleEndian(payload.Slice(5)),
                BinaryPrimitives.ReadInt64LittleEndian(payload.Slice(7)),
                payload.Slice(headerSize).ToArray());
        }

        public CameraFrame(int cameraIndex, long timestampMs, byte[] jpeg)
        {
            CameraIndex = cameraIndex;
            TimestampMs = timestampMs;
            Jpeg = jpeg;
        }
    }
}
