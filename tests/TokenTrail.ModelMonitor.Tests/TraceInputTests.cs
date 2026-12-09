using System.Reflection;

namespace TokenTrail.ModelMonitor.Tests;

public class TraceInputTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void StopIsVisibleWhenConsumerCompletesDuringInterruption(bool fromFile)
    {
        using var input = new TraceInput();
        var binding = BindingFlags.Instance | BindingFlags.NonPublic;
        var cancellation = (CancellationTokenSource)typeof(TraceInput)
            .GetField("cancellation", binding)!.GetValue(input)!;
        var complete = typeof(TraceInput).GetMethod("CompleteSource", binding)!;
        using var registration = cancellation.Token.Register(() =>
            Task.Run(() => complete.Invoke(input, [fromFile])).GetAwaiter().GetResult());
        input.Stop();
        Assert.Equal("Stopped.", input.State);
    }

    [Theory]
    [InlineData(false, "Stopped.")]
    [InlineData(true, "File loaded.")]
    public void CompletionDistinguishesLiveCaptureFromFileReplay(bool fromFile, string expected)
    {
        using var input = new TraceInput();
        typeof(TraceInput).GetMethod("CompleteSource", BindingFlags.Instance | BindingFlags.NonPublic)!
            .Invoke(input, [fromFile]);
        Assert.Equal(expected, input.State);
    }

    [Fact]
    public void LiveInputBuffersShortBurstsWithoutDroppingEvents()
    {
        using var input = new TraceInput();
        var publish = typeof(TraceInput).GetMethod("Publish", BindingFlags.Instance | BindingFlags.NonPublic)!;
        var record = new TraceRecord(DateTime.UtcNow, 0, 1, 1, Guid.Empty, Guid.Empty,
            "TokenCandidate", new Dictionary<string, string>());
        for (int index = 0; index < 5000; index++)
            publish.Invoke(input, [record, false]);
        Assert.Equal(0, input.DroppedEvents);
        Assert.Equal(5000, input.Records.Count);
    }

    [Fact]
    public void LiveInputRemainsBoundedAndReportsOverflow()
    {
        using var input = new TraceInput(bufferSizeMB: 64, queueCapacity: 32);
        var publish = typeof(TraceInput).GetMethod("Publish", BindingFlags.Instance | BindingFlags.NonPublic)!;
        var record = new TraceRecord(DateTime.UtcNow, 0, 1, 1, Guid.Empty, Guid.Empty,
            "TokenCandidate", new Dictionary<string, string>());
        for (int index = 0; index < 48; index++)
            publish.Invoke(input, [record, false]);
        Assert.Equal(16, input.DroppedEvents);
        Assert.Equal(32, input.Records.Count);
    }
}
