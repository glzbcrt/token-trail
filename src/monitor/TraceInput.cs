using System.ComponentModel;
using System.Globalization;
using System.Security;
using System.Threading.Channels;
using Microsoft.Diagnostics.Tracing;
using Microsoft.Diagnostics.Tracing.Session;

namespace TokenTrail.ModelMonitor;

public sealed class TraceInput : IDisposable
{
    public static readonly Guid Provider = new("0960522d-9e8e-42e7-83ba-55c2fbda2aba");
    private readonly object gate = new();
    private readonly CancellationTokenSource cancellation = new();
    private readonly Channel<TraceRecord> records;
    private TraceEventSession? liveSession;
    private TraceEventSession? fileSession;
    private ETWTraceEventSource? source;
    private long dropped;
    private long lost;
    private volatile bool stopped;
    public ChannelReader<TraceRecord> Records => records.Reader;
    public Task Completion { get; private set; } = Task.CompletedTask;
    public string State { get; private set; } = "Starting...";
    public bool LiveCapturePermissionDenied { get; private set; }
    public long DroppedEvents => Interlocked.Read(ref dropped);
    public long LostEvents => Interlocked.Read(ref lost);
    public int BufferSizeMB { get; }
    public int QueueCapacity { get; }

    public TraceInput(int bufferSizeMB = 128, int queueCapacity = 32768)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(bufferSizeMB);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(queueCapacity);
        BufferSizeMB = bufferSizeMB;
        QueueCapacity = queueCapacity;
        records = Channel.CreateBounded<TraceRecord>(
            new BoundedChannelOptions(queueCapacity) { SingleReader = true, SingleWriter = true });
    }

    public void OpenFile(string path) => Completion = Task.Run(() => Run(path, false, false, false, false, null));
    public void StartLive(bool details, bool text, string? savePath, bool prompt = false, bool fileIo = false) =>
        Completion = Task.Run(() => Run(null, details, text, prompt, fileIo, savePath));

    private void Run(string? path, bool details, bool text, bool prompt, bool fileIo, string? savePath)
    {
        try
        {
            lock (gate)
            {
                if (stopped) { State = "Stopped."; return; }
                if (path is not null)
                {
                    source = new ETWTraceEventSource(path);
                    State = $"Reading {path}";
                }
                else
                {
                    var name = $"TokenTrailModelMonitor-{Guid.NewGuid():N}";
                    liveSession = new TraceEventSession(name, TraceEventSessionOptions.NoRestartOnCreate)
                        { StopOnDispose = true, BufferSizeMB = BufferSizeMB };
                    source = liveSession.Source;
                    if (savePath is not null)
                    {
                        // TraceEvent's file sessions cannot expose a real-time Source.
                        // A second owned session persists the same provider independently of UI drops.
                        fileSession = new TraceEventSession(name + "-file", savePath)
                            { StopOnDispose = true, BufferSizeMB = BufferSizeMB };
                    }
                }
                source.Dynamic.All += data => ReadEvent(data, path is not null);
                _ = new FileIoDecoder(source, record => Publish(record, path is not null));
                if (path is null)
                {
                    ulong keywords = 0xB | (details ? 0x4UL : 0) | (text ? 0x10UL : 0) | (prompt ? 0x20UL : 0);
                    fileSession?.EnableProvider(Provider, TraceEventLevel.Verbose, keywords);
                    liveSession!.EnableProvider(Provider, TraceEventLevel.Verbose, keywords);
                    if (fileIo)
                    {
                        fileSession?.EnableProvider(FileIoDecoder.Provider, TraceEventLevel.Verbose, FileIoDecoder.Keywords);
                        liveSession.EnableProvider(FileIoDecoder.Provider, TraceEventLevel.Verbose, FileIoDecoder.Keywords);
                    }
                    State = savePath is null ? "Capturing live (not saved)." : $"Capturing live; saving to {savePath}";
                }
            }
            source.Process();
            Interlocked.Exchange(ref lost, Math.Max(LostEvents, source.EventsLost));
            CompleteSource(path is not null);
        }
        catch (OperationCanceledException) when (cancellation.IsCancellationRequested)
        {
            State = "Stopped.";
        }
        catch (Exception exception)
        {
            ReportFailure(exception, path is not null);
        }
        finally
        {
            lock (gate)
            {
                fileSession?.Dispose();
                liveSession?.Dispose();
                source?.Dispose();
                fileSession = null;
                liveSession = null;
                source = null;
            }
            records.Writer.TryComplete();
        }
    }

    internal void ReportFailure(Exception exception, bool fromFile)
    {
        for (Exception? cause = exception; !fromFile && cause is not null; cause = cause.InnerException)
        {
            if (cause is UnauthorizedAccessException or SecurityException or
                Win32Exception { NativeErrorCode: 5 or 1314 } ||
                cause.HResult is unchecked((int)0x80070005) or unchecked((int)0x80070522))
            {
                LiveCapturePermissionDenied = true;
                break;
            }
        }
        State = $"Capture failed: {exception.Message} Live capture requires Windows ETW permissions; ETL files can be opened without elevation.";
    }

    private void CompleteSource(bool fromFile)
    {
        State = stopped || !fromFile ? "Stopped." : "File loaded.";
    }

    private void ReadEvent(TraceEvent data, bool fromFile)
    {
        if (data.ProviderGuid != Provider) return;
        var fields = CopyFields(data);
        // TraceEvent reuses callback storage. Copy all metadata and payloads now.
        var eventName = data.EventName;
        if ((data.Opcode == TraceEventOpcode.Start && eventName.EndsWith("/Start", StringComparison.Ordinal)) ||
            (data.Opcode == TraceEventOpcode.Stop && eventName.EndsWith("/Stop", StringComparison.Ordinal)))
            eventName = eventName[..eventName.LastIndexOf('/')];
        Publish(new(data.TimeStamp.ToUniversalTime(), data.TimeStampRelativeMSec,
            data.ProcessID, data.ThreadID, data.ActivityID, data.RelatedActivityID, eventName, fields), fromFile);
    }

    internal static Dictionary<string, string> CopyFields(TraceEvent data)
    {
        var fields = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var name in data.PayloadNames)
        {
            var value = data.PayloadByName(name);
            fields[name] = value is byte[] bytes ? Convert.ToHexString(bytes)
                : Convert.ToString(value, CultureInfo.InvariantCulture) ?? "";
        }
        return fields;
    }

    private void Publish(TraceRecord record, bool fromFile)
    {
        if (fromFile)
            records.Writer.WriteAsync(record, cancellation.Token).AsTask().GetAwaiter().GetResult();
        else if (!records.Writer.TryWrite(record))
            Interlocked.Increment(ref dropped);
    }

    public void PollLoss()
    {
        lock (gate)
        {
            if (liveSession is not null && !stopped)
                Interlocked.Exchange(ref lost, Math.Max(LostEvents, liveSession.EventsLost + (fileSession?.EventsLost ?? 0)));
        }
    }

    public void Stop()
    {
        lock (gate)
        {
            if (stopped) return;
            PollLoss();
            // The reader can finish on another thread as soon as processing is interrupted.
            stopped = true;
            if (liveSession is not null)
            {
                fileSession?.Stop();
                liveSession.Stop();
            }
            else
            {
                cancellation.Cancel();
                source?.StopProcessing();
            }
        }
    }

    public void Dispose()
    {
        Stop();
        Completion.GetAwaiter().GetResult();
        cancellation.Dispose();
    }
}
