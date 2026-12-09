using System.Globalization;
using System.Text;

namespace TokenTrail.ModelMonitor;

public sealed class PromptCapture(string subject = "prompt")
{
    private readonly Dictionary<int, byte[]> chunks = [];
    private ulong? original;
    private int captured;
    private int received;
    private bool malformed;
    private string? text;
    public bool Available => original is not null;
    public bool Complete => Available && !malformed && received == captured;
    public bool Truncated => original > (ulong)captured;
    public bool Malformed => malformed;

    public void Add(TraceRecord record)
    {
        if (!ulong.TryParse(record.Get("OriginalBytes"), CultureInfo.InvariantCulture, out var length) ||
            record.Integer("CapturedBytes") is not int size || size < 0 || size > 262144 ||
            record.Integer("Offset") is not int offset || offset < 0 || offset > size || offset % 4096 != 0 ||
            (size != 0 && offset == size) || length < (ulong)size ||
            record.Flag("Truncated") != (length > (ulong)size))
        {
            malformed = true;
            return;
        }
        if (original is not null && (original != length || captured != size))
        {
            malformed = true;
            return;
        }
        var hex = record.Get("Bytes");
        if (hex.Length != Math.Min(4096, size - offset) * 2)
        {
            malformed = true;
            return;
        }
        byte[] bytes;
        try { bytes = Convert.FromHexString(hex); }
        catch (FormatException) { malformed = true; return; }
        original = length;
        captured = size;
        if (chunks.TryGetValue(offset, out var previous))
        {
            if (!previous.AsSpan().SequenceEqual(bytes)) malformed = true;
            return;
        }
        chunks[offset] = bytes;
        received += bytes.Length;
        text = null;
    }

    // Decode after joining bytes: a chunk can end in the middle of a UTF-8 scalar.
    public string Text
    {
        get
        {
            if (text is not null) return text;
            using var buffer = new System.IO.MemoryStream();
            CopyPrefixTo(buffer);
            return text = Encoding.UTF8.GetString(buffer.GetBuffer(), 0, (int)buffer.Length);
        }
    }

    public void CopyPrefixTo(System.IO.Stream destination)
    {
        for (int offset = 0; chunks.TryGetValue(offset, out var bytes); offset += 4096)
        {
            destination.Write(bytes);
            if (bytes.Length < 4096) break;
        }
    }

    public string DisplayText => Text.Replace("\0", "\\0");
    public string Status => !Available
        ? malformed ? $"Invalid {subject} metadata; no {subject} can be reconstructed."
            : $"No {subject} captured. Enable Rendered prompt / input before capture (keyword 0x20 plus inference keyword 0x2). Older traces and rejected requests may have no {subject}."
        : $"{ByteSize.Format((ulong)received)} received / {ByteSize.Format((ulong)captured)} captured UTF-8; " +
          $"{ByteSize.Format(original.GetValueOrDefault())} original. " +
          (malformed ? $"Inconsistent {subject} data; do not treat this as a complete {subject}. " :
              !Complete ? "Incomplete capture: only the contiguous prefix is shown. " : "") +
          (Truncated ? $"Truncated at the {ByteSize.Format(262144)} capture limit; the prefix may end inside a UTF-8 character. " : "") +
          (Text.Contains('\0') ? "NUL bytes are displayed and copied as \\0." : "");
}
