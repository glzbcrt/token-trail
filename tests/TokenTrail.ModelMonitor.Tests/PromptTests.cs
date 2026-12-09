using System.Globalization;
using System.Text;

namespace TokenTrail.ModelMonitor.Tests;

public class PromptTests
{
    private static TraceRecord Chunk(byte[] bytes, int offset, int captured, ulong original) =>
        new(DateTime.UtcNow, 0, 1, 1, Guid.NewGuid(), Guid.Empty, "PromptChunk",
            new Dictionary<string, string>
            {
                ["OriginalBytes"] = original.ToString(CultureInfo.InvariantCulture),
                ["CapturedBytes"] = captured.ToString(CultureInfo.InvariantCulture),
                ["Offset"] = offset.ToString(CultureInfo.InvariantCulture),
                ["Bytes"] = Convert.ToHexString(bytes),
                ["Truncated"] = (original > (ulong)captured).ToString()
            });

    [Fact]
    public void ReassemblesReorderedChunksAcrossUtf8AndPreservesNul()
    {
        var expected = new string('A', 4095) + "\U0001F30D\0Z";
        var bytes = Encoding.UTF8.GetBytes(expected);
        var prompt = new PromptCapture();
        prompt.Add(Chunk(bytes[4096..], 4096, bytes.Length, (ulong)bytes.Length));
        Assert.False(prompt.Complete);
        Assert.Empty(prompt.Text);
        prompt.Add(Chunk(bytes[..4096], 0, bytes.Length, (ulong)bytes.Length));
        prompt.Add(Chunk(bytes[..4096], 0, bytes.Length, (ulong)bytes.Length));
        Assert.True(prompt.Complete);
        Assert.Equal(expected, prompt.Text);
        Assert.EndsWith("\\0Z", prompt.DisplayText);
    }

    [Fact]
    public void MissingMiddleDoesNotConcatenateUnrelatedFragments()
    {
        var prompt = new PromptCapture();
        prompt.Add(Chunk(Enumerable.Repeat((byte)'A', 4096).ToArray(), 0, 8200, 8200));
        prompt.Add(Chunk(Enumerable.Repeat((byte)'Z', 8).ToArray(), 8192, 8200, 8200));
        Assert.False(prompt.Complete);
        Assert.Equal(new string('A', 4096), prompt.Text);
        Assert.Contains("Incomplete capture", prompt.Status);
    }

    [Fact]
    public void CaptureLimitIsExplicitRatherThanPretendingPromptIsComplete()
    {
        var prompt = new PromptCapture();
        var bytes = Enumerable.Repeat((byte)'A', 4096).ToArray();
        for (int offset = 0; offset < 262144; offset += 4096)
            prompt.Add(Chunk(bytes, offset, 262144, 300000));
        Assert.True(prompt.Complete);
        Assert.True(prompt.Truncated);
        Assert.Equal(262144, prompt.Text.Length);
        Assert.Contains("Truncated", prompt.Status);
        Assert.Contains("262.14 kB (262,144 bytes)", prompt.Status);
        Assert.Contains("300 kB (300,000 bytes)", prompt.Status);
    }

    [Fact]
    public void InvalidSizesAndConflictingDuplicatesAreRejected()
    {
        var invalid = new PromptCapture();
        invalid.Add(Chunk([], 0, 262145, 262145));
        Assert.False(invalid.Available);
        Assert.False(invalid.Complete);
        var conflict = new PromptCapture();
        conflict.Add(Chunk([(byte)'A'], 0, 1, 1));
        conflict.Add(Chunk([(byte)'B'], 0, 1, 1));
        Assert.False(conflict.Complete);
        Assert.Equal("A", conflict.Text);
        Assert.Contains("Inconsistent", conflict.Status);
    }

    [Fact]
    public void EmptyCapturedPromptIsDifferentFromMissingPrompt()
    {
        var prompt = new PromptCapture();
        Assert.False(prompt.Available);
        prompt.Add(Chunk([], 0, 0, 0));
        Assert.True(prompt.Available);
        Assert.True(prompt.Complete);
        Assert.Empty(prompt.Text);
    }
}
