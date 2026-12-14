using System.ComponentModel;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;

namespace TokenTrail.ModelMonitor.Tests;

public class TraceInputTests
{
    [Fact]
    public void LivePermissionFailuresAreRecognizedIncludingWrappedWindowsErrors()
    {
        foreach (var error in new Exception[] {
            new UnauthorizedAccessException("ETW access denied"),
            new Win32Exception(5), new Win32Exception(1314),
            new COMException("Access denied", unchecked((int)0x80070005)),
            new InvalidOperationException("Cannot start ETW", new UnauthorizedAccessException()) })
        {
            using var input = new TraceInput();
            input.ReportFailure(error, fromFile: false);
            Assert.True(input.LiveCapturePermissionDenied, error.ToString());
            Assert.Contains(error.Message, input.State);
        }
    }

    [Fact]
    public void FileReplayAndOtherCaptureErrorsDoNotClaimLivePermissionDenial()
    {
        using var replay = new TraceInput();
        replay.ReportFailure(new UnauthorizedAccessException("Cannot read ETL"), fromFile: true);
        Assert.False(replay.LiveCapturePermissionDenied);
        using var live = new TraceInput();
        live.ReportFailure(new IOException("Disk full"), fromFile: false);
        Assert.False(live.LiveCapturePermissionDenied);
    }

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
