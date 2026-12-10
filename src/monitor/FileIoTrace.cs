using System.Buffers.Binary;
using System.Globalization;
using System.Text;
using Microsoft.Diagnostics.Tracing;

namespace TokenTrail.ModelMonitor;

public sealed record FileOperation(TraceRecord Record)
{
    public DateTime Timestamp => Record.Timestamp;
    public double RelativeMs => Record.RelativeMs;
    public string Operation => Record.Name == "FileOpen" ? "Open/create" : "Read";
    public string Process => Record.ProcessId >= 0 ? Record.ProcessId.ToString(CultureInfo.InvariantCulture) : "Unknown";
    public string Thread => Record.ThreadId >= 0 ? Record.ThreadId.ToString(CultureInfo.InvariantCulture) : "Unknown";
    public string Path => Record.Get("FileName") is { Length: > 0 } path ? path : "(path not captured)";
    public ulong? RequestedBytes => Unsigned(Record.Get("IOSize"));
    public string RequestedSize => RequestedBytes is ulong bytes ? ByteSize.Format(bytes) : "";
    public ulong? Offset => Unsigned(Record.Get("ByteOffset"));
    public string Source => Record.Get("Source");

    internal static ulong? Unsigned(string value) =>
        ulong.TryParse(value.StartsWith("0x", StringComparison.OrdinalIgnoreCase) ? value[2..] : value,
            value.StartsWith("0x", StringComparison.OrdinalIgnoreCase) ? NumberStyles.HexNumber : NumberStyles.None,
            CultureInfo.InvariantCulture, out var number) ? number : null;
}

public sealed class FileIoTrace(int capacity = 10000)
{
    private readonly Queue<FileOperation> operations = [];
    private readonly List<FileOperation> modelOperations = [];
    private readonly HashSet<FileOperation> archived = new(ReferenceEqualityComparer.Instance);
    private readonly Dictionary<string, HashSet<int>> modelPaths = new(StringComparer.OrdinalIgnoreCase);
    private readonly Queue<(string Path, int Process)> modelPathOrder = [];
    public IReadOnlyCollection<FileOperation> Operations => operations;
    public IReadOnlyList<FileOperation> ModelOperations => modelOperations;
    public bool HasModelPaths => modelPaths.Count > 0;
    public long Evicted { get; private set; }

    public IEnumerable<FileOperation> ForLoad(TraceRecord load)
    {
        var paths = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            Normalize(load.Get("WeightsPath")), Normalize(load.Get("WeightsNativePath"))
        };
        paths.Remove("");
        return modelOperations.Where(operation =>
            (operation.Record.ProcessId < 0 || operation.Record.ProcessId == load.ProcessId) &&
            paths.Contains(Normalize(operation.Record.Get("FileName"))));
    }

    public void RetainLoads(IReadOnlyList<TraceRecord> loads)
    {
        var retained = loads.SelectMany(ForLoad).ToHashSet(ReferenceEqualityComparer.Instance);
        modelOperations.RemoveAll(operation => !retained.Contains(operation));
        var recent = operations.Where(retained.Contains).ToArray();
        operations.Clear();
        foreach (var operation in recent) operations.Enqueue(operation);
        archived.Clear();
        archived.UnionWith(recent);
        modelPaths.Clear();
        modelPathOrder.Clear();
        foreach (var load in loads)
        {
            Register(load.Get("WeightsPath"), load.ProcessId);
            Register(load.Get("WeightsNativePath"), load.ProcessId);
        }
        modelOperations.TrimExcess();
        operations.TrimExcess();
        archived.TrimExcess();
    }

    public void Add(TraceRecord record)
    {
        if (!record.IsFileIo && record.Name == "ModelLoadStart")
        {
            Register(record.Get("WeightsPath"), record.ProcessId);
            Register(record.Get("WeightsNativePath"), record.ProcessId);
            foreach (var operation in operations) ArchiveModelOperation(operation);
            return;
        }
        if (!record.IsFileIo || record.Name is not ("FileOpen" or "FileRead")) return;
        var next = new FileOperation(record);
        operations.Enqueue(next);
        ArchiveModelOperation(next);
        while (operations.Count > Math.Max(0, capacity))
        {
            archived.Remove(operations.Dequeue());
            Evicted++;
        }
    }

    private void ArchiveModelOperation(FileOperation operation)
    {
        if (IsModelOperation(operation) && archived.Add(operation))
            modelOperations.Add(operation);
    }

    private void Register(string path, int process)
    {
        path = Normalize(path);
        if (!(path.StartsWith(@"\\", StringComparison.Ordinal) ||
              path.StartsWith(@"\Device\", StringComparison.OrdinalIgnoreCase) ||
              path.StartsWith("Volume{", StringComparison.OrdinalIgnoreCase) ||
              path.Length >= 3 && char.IsAsciiLetter(path[0]) && path[1] == ':' && path[2] == '\\')) return;
        if (!modelPaths.TryGetValue(path, out var processes))
            modelPaths[path] = processes = [];
        if (!processes.Add(process)) return;
        modelPathOrder.Enqueue((path, process));
        while (modelPathOrder.Count > 512)
        {
            var oldest = modelPathOrder.Dequeue();
            var owners = modelPaths[oldest.Path];
            owners.Remove(oldest.Process);
            if (owners.Count == 0) modelPaths.Remove(oldest.Path);
        }
    }

    private bool IsModelOperation(FileOperation operation) =>
        modelPaths.TryGetValue(Normalize(operation.Record.Get("FileName")), out var processes) &&
        (operation.Record.ProcessId < 0 || processes.Contains(operation.Record.ProcessId));

    private static string Normalize(string path)
    {
        path = path.Replace('/', '\\');
        if (path.StartsWith(@"\\?\", StringComparison.Ordinal) || path.StartsWith(@"\??\", StringComparison.Ordinal))
        {
            path = path[4..];
            if (path.StartsWith(@"UNC\", StringComparison.OrdinalIgnoreCase)) path = @"\\" + path[4..];
        }
        return path;
    }
}

internal sealed class FileIoDecoder
{
    internal static readonly Guid Provider = new("edd08927-9cc4-4e65-b970-c2560fb5c289");
    // Filename, general I/O (including close), create, and read. No write keyword.
    internal const ulong Keywords = 0x10 | 0x20 | 0x80 | 0x100;
    private const int MaxNames = 20000;
    private readonly Dictionary<string, string> objects = new(StringComparer.Ordinal);
    private readonly Dictionary<string, string> names = new(StringComparer.Ordinal);
    private readonly Action<TraceRecord> emit;

    internal FileIoDecoder(ETWTraceEventSource source, Action<TraceRecord> emit)
    {
        this.emit = emit;
        // Do not translate capture-machine device names using monitor-machine drive mappings.
        source.Kernel.KernelPathToUserPathMapper = path => path;
        source.Kernel.FileIOCreate += data =>
            Publish(data, TraceInput.CopyFields(data), "FileOpen", "Windows kernel (classic)");
        source.Kernel.FileIORead += data =>
        {
            var fields = TraceInput.CopyFields(data);
            fields["IOSize"] = unchecked((uint)data.IoSize).ToString(CultureInfo.InvariantCulture);
            fields["ByteOffset"] = unchecked((ulong)data.Offset).ToString(CultureInfo.InvariantCulture);
            Publish(data, fields, "FileRead", "Windows kernel (classic)");
        };
        source.Dynamic.All += ReadManifestEvent;
    }

    private void ReadManifestEvent(TraceEvent data)
    {
        if (data.ProviderGuid != Provider) return;
        var id = (int)data.ID;
        if (id is not (10 or 11 or 12 or 14 or 15)) return;
        var fields = ManifestFields(data, id);
        if (fields is null) return;
        var fileObject = fields.GetValueOrDefault("FileObject", "");
        var fileKey = fields.GetValueOrDefault("FileKey", "");
        var path = fields.GetValueOrDefault("FileName", "");
        switch (id)
        {
            case 10:
                Remember(names, fileKey, path);
                return;
            case 11:
                names.Remove(fileKey);
                return;
            case 14:
                objects.Remove(fileObject);
                return;
            case 12:
                // An object address may be reused, including after a failed open.
                objects.Remove(fileObject);
                Remember(objects, fileObject, path);
                break;
            case 15:
                if (!objects.TryGetValue(fileObject, out path))
                    names.TryGetValue(fileKey, out path);
                fields["FileName"] = path ?? "";
                break;
        }
        Publish(data, fields, id == 12 ? "FileOpen" : "FileRead", "Microsoft-Windows-Kernel-File");
    }

    private static Dictionary<string, string>? ManifestFields(TraceEvent data, int id)
    {
        // Dynamic's template can describe a newer version than this event.
        // Decode the documented v0/v1 layouts using the event's own version.
        if (data.Version > 1 || data.PointerSize is not (4 or 8)) return null;
        var bytes = data.EventData();
        int p = data.PointerSize;
        bool v0 = data.Version == 0;
        int minimum = id switch
        {
            10 or 11 => p + 2,
            12 => (v0 ? 3 * p : 2 * p + 4) + 14,
            14 => v0 ? 4 * p : 3 * p + 4,
            15 => v0 ? 8 + 4 * p + 8 : 8 + 3 * p + 16,
            _ => int.MaxValue
        };
        if (bytes.Length < minimum) return null;
        var fields = new Dictionary<string, string>(StringComparer.Ordinal);
        ulong U64(int offset) => BinaryPrimitives.ReadUInt64LittleEndian(bytes.AsSpan(offset));
        uint U32(int offset) => BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(offset));
        void Pointer(string name, int offset) =>
            fields[name] = (p == 8 ? U64(offset) : U32(offset)).ToString(CultureInfo.InvariantCulture);
        void UInt32(string name, int offset) => fields[name] = U32(offset).ToString(CultureInfo.InvariantCulture);
        void Path(int offset)
        {
            int end = offset;
            while (end + 1 < bytes.Length && (bytes[end] != 0 || bytes[end + 1] != 0)) end += 2;
            fields["FileName"] = Encoding.Unicode.GetString(bytes, offset, end - offset);
        }
        if (id is 10 or 11)
        {
            Pointer("FileKey", 0);
            Path(p);
        }
        else if (id == 12)
        {
            Pointer("Irp", 0);
            Pointer("FileObject", v0 ? 2 * p : p);
            if (v0) Pointer("ThreadId", p);
            else UInt32("IssuingThreadId", 2 * p);
            int options = v0 ? 3 * p : 2 * p + 4;
            UInt32("CreateOptions", options);
            UInt32("CreateAttributes", options + 4);
            UInt32("ShareAccess", options + 8);
            Path(options + 12);
        }
        else
        {
            int start = id == 15 ? 8 : 0;
            Pointer("Irp", start);
            Pointer("FileObject", start + (v0 ? 2 * p : p));
            Pointer("FileKey", start + (v0 ? 3 * p : 2 * p));
            if (v0) Pointer("ThreadId", start + p);
            else UInt32("IssuingThreadId", start + 3 * p);
            if (id == 15)
            {
                fields["ByteOffset"] = U64(0).ToString(CultureInfo.InvariantCulture);
                int size = v0 ? start + 4 * p : start + 3 * p + 4;
                UInt32("IOSize", size);
                UInt32("IOFlags", size + 4);
                if (!v0) UInt32("ExtraFlags", size + 8);
            }
        }
        return fields;
    }

    private static void Remember(Dictionary<string, string> cache, string key, string path)
    {
        if (key.Length == 0 || FileOperation.Unsigned(key) == 0 || path.Length == 0) return;
        if (cache.Count >= MaxNames) cache.Clear();
        cache[key] = path;
    }

    private void Publish(TraceEvent data, Dictionary<string, string> fields, string name, string source)
    {
        var thread = data.ThreadID;
        var process = data.ProcessID;
        if (data.ProviderGuid == Provider)
        {
            var issuing = FileOperation.Unsigned(fields.GetValueOrDefault("IssuingThreadId",
                fields.GetValueOrDefault("ThreadId", "")));
            if (issuing is > 0 and <= int.MaxValue)
            {
                thread = (int)issuing.Value;
                // A completion can be emitted on another thread. Its header PID
                // does not identify the issuing process without thread metadata.
                if (thread != data.ThreadID) process = -1;
            }
        }
        fields["Source"] = source;
        fields["HeaderProcessId"] = data.ProcessID.ToString(CultureInfo.InvariantCulture);
        fields["HeaderThreadId"] = data.ThreadID.ToString(CultureInfo.InvariantCulture);
        emit(new(data.TimeStamp.ToUniversalTime(), data.TimeStampRelativeMSec, process, thread,
            Guid.Empty, Guid.Empty, name, fields) { IsFileIo = true });
    }
}
