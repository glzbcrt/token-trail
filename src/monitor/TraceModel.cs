using System.Globalization;
using System.Text;

namespace TokenTrail.ModelMonitor;

public sealed record TraceRecord(DateTime Timestamp, double RelativeMs, int ProcessId, int ThreadId,
    Guid ActivityId, Guid RelatedActivityId, string Name, IReadOnlyDictionary<string, string> Fields)
{
    public bool IsFileIo { get; init; }
    public string Get(string name) => Fields.GetValueOrDefault(name, "");
    public int? Integer(string name) => int.TryParse(Get(name), CultureInfo.InvariantCulture, out var n) ? n : null;
    public double? Number(string name) => double.TryParse(Get(name), NumberStyles.Float, CultureInfo.InvariantCulture, out var n) ? n : null;
    public bool Flag(string name) => Get(name) is "True" or "true" or "1";
    public string DisplayValue(string name)
    {
        var value = Get(name);
        bool size = name == "Bytes"
            ? Name is "TensorGpuAllocated" or "TensorCopyStart" or "TensorCopyStop"
            : name.EndsWith("Bytes", StringComparison.Ordinal) || name is "IOSize" or "KvBytesPerToken";
        return size && FileOperation.Unsigned(value) is ulong bytes ? ByteSize.Format(bytes) : value;
    }
    public string Details => string.Join(" | ", Fields.OrderBy(p => IsFileIo ? p.Key switch
        { "FileName" => 0, "IOSize" => 1, "ByteOffset" => 2, _ => 3 } : 0)
        .Select(p => $"{p.Key}={DisplayValue(p.Key)}"));
}

public sealed class TokenStep(int index, RequestTrace? request = null)
{
    public int Index { get; } = index;
    public int? SelectedId { get; set; }
    public TraceRecord? Sampling { get; set; }
    public TraceRecord? Thinking { get; set; }
    public Dictionary<int, TraceRecord> Candidates { get; } = [];
    public Dictionary<int, (byte[] Bytes, bool Truncated)> Text { get; } = [];
    public bool IsReasoning => Thinking is not null || SelectedId is 151667 or 151668;
    public string Display => $"{Index}: {SelectedId?.ToString() ?? "?"} {(IsReasoning ? "[thinking] " : "")}{TokenText(SelectedId)}";
    public bool IsNonTopSelection => SelectedId is >= 0 &&
        Candidates.Values.FirstOrDefault(candidate => candidate.Integer("Rank") == 1)?.Integer("TokenId") is int topId &&
        topId >= 0 && topId != SelectedId;

    public string TokenText(int? id)
    {
        if (id is null || !Text.TryGetValue(id.Value, out var text))
            return id switch { 151667 => "<think>", 151668 => "</think>", _ => "(text not captured)" };
        var decoded = Encoding.UTF8.GetString(text.Bytes);
        return decoded.Replace("\0", "\\0").Replace("\r", "\\r").Replace("\n", "\\n")
            .Replace("\t", "\\t") + (text.Truncated ? " [truncated]" : "");
    }

    public IEnumerable<CandidateRow> Rows
    {
        get
        {
            double? cumulative = 0;
            var temperature = request?.GenerationStart?.Number("Temperature");
            int nextRank = 1;
            foreach (var candidate in Candidates.Values.OrderBy(e => e.Integer("Rank")))
            {
                var rank = candidate.Integer("Rank");
                var id = candidate.Integer("TokenId");
                var logit = candidate.Number("RawLogit");
                double? temperatureLogit = null;
                if (candidate.Flag("SamplerApplied") && temperature is > 0 && double.IsFinite(temperature.Value) &&
                    logit is double raw && double.IsFinite(raw))
                {
                    var scaled = raw / temperature.Value;
                    if (double.IsFinite(scaled)) temperatureLogit = scaled;
                }
                var probability = candidate.Flag("SamplerApplied") ? candidate.Number("SamplingProbability") : null;
                double? start = null, end = null;
                if (rank == nextRank && probability is >= 0 and <= 1 && cumulative is double previous)
                {
                    start = previous;
                    end = previous + probability.Value;
                    nextRank++;
                }
                cumulative = end;
                yield return new(rank, id, TokenText(id), Bytes(id), logit,
                    candidate.Number("RawProbability"), probability, candidate.Flag("Selected"), start, end, temperatureLogit);
            }
        }
    }

    public string RandomDrawDetails
    {
        get
        {
            if (Sampling is not { } sampling || sampling.Get("RandomDraw").Length == 0)
                return "Random draw (u): not captured.";
            if (!sampling.Flag("RandomDraw")) return "Random draw (u): not used.";
            return sampling.Number("UniformDraw") is double uniform && double.IsFinite(uniform) && uniform is >= 0 and < 1
                ? $"Random draw (u): {DecimalDisplayConverter.Format(uniform, CultureInfo.InvariantCulture)}"
                : "Random draw (u): not captured.";
        }
    }

    public string Bytes(int? id) => id is not null && Text.TryGetValue(id.Value, out var text)
        ? Convert.ToHexString(text.Bytes) : "";

    public IReadOnlyList<DetailSection> DetailSections
    {
        get
        {
            List<DetailSection> sections =
            [
                new("Selected token",
                [
                    new("Output index", Index.ToString(CultureInfo.InvariantCulture)),
                    new("Selected ID", SelectedId?.ToString(CultureInfo.InvariantCulture) ?? "(not captured)"),
                    new("Text", TokenText(SelectedId)),
                    new("Bytes", SelectedId is int id && Text.ContainsKey(id)
                        ? Bytes(id) is { Length: > 0 } bytes ? bytes : "(empty)" : "(not captured)"),
                    new("Raw top-20 coverage", $"{Candidates.Count}/20 candidates captured.")
                ])
            ];
            if (IsReasoning)
                sections.Add(new("Thinking",
                [
                    new("Kind", Thinking?.Get("Kind") is { Length: > 0 } kind ? kind :
                        SelectedId == 151667 ? "start" : SelectedId == 151668 ? "end" : "content"),
                    new("Reasoning tokens (including markers)", Thinking?.Get("ReasoningTokens") is { Length: > 0 } count
                        ? count : "(not captured)"),
                    new("Forced", Thinking?.Get("Forced") is { Length: > 0 } forced ? forced : "(not captured)")
                ]));
            var sampling = Sampling;
            if (sampling is null)
            {
                sections.Add(new("Sampling", [new("Status", "Sampling diagnostics were not captured.")]));
                return sections;
            }
            string Value(string key) => sampling.Get(key) is { Length: > 0 } value ? value : "(not captured)";
            bool applied = sampling.Flag("SamplerApplied");
            sections.Add(new("Probabilities",
            [
                new("Raw logit", Value("RawLogit")),
                new("Raw probability", Value("RawProbability")),
                new("Sampling probability", applied ? Value("SamplingProbability") : "not applied"),
                new("Selection probability", Value("SelectionProbability"))
            ]));
            List<DetailField> sampler =
            [
                new("Success", Value("Success")),
                new("Error", sampling.Get("Error") is { Length: > 0 } error ? error : "(none reported)"),
                new("Source", Value("SelectionSource")),
                new("Sampler applied", Value("SamplerApplied"))
            ];
            if (applied)
                sampler.AddRange([
                    new("After top-k", Value("AfterTopK")),
                    new("After top-p", Value("AfterTopP")),
                    new("Retained mass", Value("TopPRetainedMass")),
                    new("Entropy (nats)", Value("SamplingEntropyNats"))
                ]);
            else
                sampler.Add(new("Status", "Sampler bypassed; no filtered distribution or sampler entropy."));
            sections.Add(new("Sampler", sampler));
            sections.Add(new("Randomness",
            [
                new("Random draw", Value("RandomDraw")),
                new("Uniform", sampling.Flag("RandomDraw") ? Value("UniformDraw") : "not used"),
                new("PRNG before", applied ? Value("RandomStateBefore") : "not applied"),
                new("PRNG after", applied ? Value("RandomStateAfter") : "not applied")
            ]));
            return sections;
        }
    }

    public string SelectionDetails => string.Join("\n\n", DetailSections.Select(section =>
        section.Title + "\n" + string.Join("\n", section.Fields.Select(detail => $"{detail.Label}: {detail.Value}"))));
}

public sealed record DetailField(string Label, string Value);
public sealed record DetailSection(string Title, IReadOnlyList<DetailField> Fields);

public sealed record CandidateRow(int? Rank, int? TokenId, string Text, string Bytes,
    double? Logit, double? RawProbability, double? SamplingProbability, bool Selected,
    double? RangeStart, double? RangeEnd, double? TemperatureLogit)
{
    public double? Cdf => RangeEnd;
}

public sealed class RequestTrace(Guid activity, int processId, DateTime first)
{
    public Guid ActivityId { get; } = activity;
    public int ProcessId { get; } = processId;
    public DateTime FirstSeen { get; set; } = first;
    public List<TraceRecord> Events { get; } = [];
    public SortedDictionary<int, TokenStep> Tokens { get; } = [];
    public PromptCapture Prompt { get; } = new();
    public TextHeadCapture Head { get; } = new();
    public DecisionCapture Decisions { get; } = new();
    public KvCacheTrace Cache { get; } = new();
    public TraceRecord? HttpStart { get; set; }
    public TraceRecord? HttpStop { get; set; }
    public TraceRecord? GenerationStart { get; set; }
    public TraceRecord? GenerationStop { get; set; }
    public bool Loading { get; set; }
    public TraceRecord? LoadStart { get; set; }
    public TraceRecord? LoadStop { get; set; }
    public bool Truncated { get; set; }
    public bool SourceEnded { get; set; }
    public bool IsCompleted => SourceEnded || HttpStop is not null ||
        HttpStart is null && (Loading ? LoadStop is not null :
            GenerationStop is not null || Head.Stop is not null || Decisions.Stop is not null);
    public bool IsHead => Head.Seen || HttpStart?.Get("Path") is "/v1/embeddings" or "/v1/score";
    public bool IsDecision => Decisions.Seen || HttpStart?.Get("Path") == "/v1/decisions";
    public KvCacheTrace? CacheFor(TraceRecord record) => record.Integer("DecisionQuestionIndex") is int index && index >= 0
        ? Decisions.Questions.GetValueOrDefault(index)?.Cache : Cache;
    public bool IsScore => Head.Kind == "score" || HttpStart?.Get("Path") == "/v1/score";
    public string Method => HttpStart?.Get("Method") ?? (Loading ? "LOAD" : "INFERENCE");
    public string Path => HttpStart?.Get("Path") ?? (Loading
        ? LoadStart?.Get("WeightsPath") is { Length: > 0 } path ? path : "Server lifecycle"
        : "(HTTP start not captured)");
    public string Status => HttpStop is not null ? $"{HttpStop.Get("StatusCode")} {HttpStop.Get("Outcome")}"
        : Loading && LoadStop is not null ? (LoadStop.Flag("Success") ? "Loaded" : "Load failed")
        : Head.Stop is not null ? (Head.Stop.Flag("Success") ? "Head completed" : "Head failed")
        : Decisions.Stop is not null ? (Decisions.Stop.Flag("Success") ? "Decisions completed" : "Decisions failed")
        : SourceEnded ? "Incomplete" : Loading ? "Loading" : HttpStart is not null ? "Running" : "Open / start may be missing";
    public double? Duration => HttpStop?.Number("ElapsedMs") ?? Decisions.Stop?.Number("ElapsedMs") ?? Head.Stop?.Number("ElapsedMs")
        ?? GenerationStop?.Number("ElapsedMs") ?? LoadStop?.Number("ElapsedMs");
    public int? PromptTokens => Decisions.Stop?.Integer("InputTokens") ?? Head.Start?.Integer("InputTokens") ?? GenerationStart?.Integer("PromptTokens");
    public int? OutputTokens => GenerationStop?.Integer("CompletionTokens");
    public double? FirstTokenMs => GenerationStop?.Flag("FirstTokenAvailable") == true
        ? GenerationStop.Number("TimeToFirstTokenMs") : null;
    public string Settings => IsDecision
        ? "Constrained single-token LM scoring | vocabulary projection | no sampler | not calibrated"
        : IsHead ? Head.Start is null ? "No head configuration captured."
        : $"{Head.Start.Get("HeadName")} | {Head.Start.Get("InputDimensions")} -> {Head.Start.Get("OutputDimensions")} values | " +
          $"{Head.Start.Get("Pooling")} / {Head.Start.Get("Normalization")} | no sampler or vocabulary projection"
        : GenerationStart is null ? "No generation settings captured."
        : string.Join("    ", new[] { "Model", "Seed", "RandomAlgorithm", "Temperature", "TopK", "TopP", "SamplingOrder" }
            .Select(k => $"{k}: {GenerationStart.Get(k)}"));
    public string Warning => string.Join(" ", new[] {
        HttpStart is null && !Loading ? "HTTP start missing (older trace, disabled HTTP keyword, or partial capture)." : "",
        SourceEnded && HttpStop is null && !Loading ? "HTTP completion missing." : "",
        SourceEnded && GenerationStart is not null && GenerationStop is null ? "Generation completion missing." : "",
        SourceEnded && Head.Seen && Head.Start is null ? "Head start missing." : "",
        SourceEnded && Head.Seen && Head.Stop is null ? "Head completion missing." : "",
        IsHead ? "Experimental heads: contextual embeddings are not retrieval-trained; scalar weights are untrained." : "",
        IsDecision ? "Experimental Decisions-style text scoring, not a trained decision head or calibrated confidence." : "",
        SourceEnded && Decisions.Seen && Decisions.Start is null ? "Decision start missing." : "",
        SourceEnded && Decisions.Seen && Decisions.Stop is null ? "Decision completion missing." : "",
        Truncated ? "Details truncated by Model Monitor retention limits." : "",
        Tokens.Count == 0 && GenerationStart is not null ? "No token diagnostics captured." : ""
    }.Where(s => s.Length > 0));
}

// Both live and file adapters feed the same UI-independent reconstruction.
public sealed class TraceStore(int maxRequests = 200, int maxEvents = 50000, int maxEventsPerRequest = 10000,
    int maxFileOperations = 10000)
{
    private readonly Dictionary<(int Pid, Guid Activity), RequestTrace> activities = [];
    private readonly Dictionary<(int Pid, Guid Activity), RequestTrace> retainedLoads = [];
    public FileIoTrace FileIo { get; } = new(maxFileOperations);
    public List<RequestTrace> Requests { get; } = [];
    public IEnumerable<RequestTrace> Rows => Requests.Concat(retainedLoads.Values).OrderBy(row => row.FirstSeen);
    public int EventCount { get; private set; }
    public long EvictedRequests { get; private set; }
    public long DiscardedDetails { get; private set; }

    public IEnumerable<TraceRecord> EventsFor(RequestTrace request)
    {
        IEnumerable<TraceRecord> records = request.Events;
        if (request.Loading && request.LoadStart is { } load)
        {
            if (!request.Events.Contains(load)) records = records.Append(load);
            if (request.LoadStop is { } stop && !request.Events.Contains(stop)) records = records.Append(stop);
            records = records.Concat(FileIo.ForLoad(load).Select(operation => operation.Record));
        }
        return records.OrderBy(record => record.RelativeMs);
    }

    public void Add(TraceRecord record)
    {
        FileIo.Add(record);
        if (record.IsFileIo)
        {
            return;
        }
        if (record.ActivityId == Guid.Empty) return;
        var key = (record.ProcessId, record.ActivityId);
        var root = record.RelatedActivityId == Guid.Empty ? key : (record.ProcessId, record.RelatedActivityId);
        if (!activities.TryGetValue(root, out var request))
        {
            if (!retainedLoads.Remove(root, out request))
                request = new(root.Item2, record.ProcessId, record.Timestamp);
            activities[root] = request;
            Requests.Add(request);
        }
        activities[key] = request;
        request.FirstSeen = record.Timestamp < request.FirstSeen ? record.Timestamp : request.FirstSeen;
        request.SourceEnded = false;
        if (record.Name.StartsWith("Tensor", StringComparison.Ordinal)) request.Loading = true;
        switch (record.Name)
        {
            case "HttpRequestStart": request.HttpStart = record; break;
            case "HttpRequestStop": request.HttpStop = record; break;
            case "GenerationStart": request.GenerationStart = record; break;
            case "GenerationStop": request.GenerationStop = record; break;
            case "PromptChunk": request.Prompt.Add(record); break;
            case "ModelLoadStart": request.Loading = true; request.LoadStart = record; break;
            case "ModelLoadStop": request.Loading = true; request.LoadStop = record; break;
        }
        if (record.Name.StartsWith("TextHead", StringComparison.Ordinal)) request.Head.Add(record);
        if (record.Name.StartsWith("Decision", StringComparison.Ordinal) ||
            record.Name.StartsWith("KvCache", StringComparison.Ordinal) && record.Integer("DecisionQuestionIndex") >= 0)
            request.Decisions.Add(record);
        else if (record.Name.StartsWith("KvCache", StringComparison.Ordinal)) request.Cache.Add(record);
        if (request.Events.Count < Math.Min(maxEventsPerRequest, maxEvents))
        {
            request.Events.Add(record);
            EventCount++;
            var index = record.Integer("OutputIndex");
            if (index >= 0)
            {
                if (!request.Tokens.TryGetValue(index.Value, out var token))
                    request.Tokens[index.Value] = token = new(index.Value, request);
                var id = record.Integer("TokenId");
                if (record.Name == "SamplingStop")
                {
                    token.Sampling = record;
                    token.SelectedId = record.Integer("SelectedTokenId");
                }
                if (record.Name == "ThinkingToken")
                {
                    token.Thinking = record;
                    token.SelectedId = id;
                }
                if (record.Name == "ThinkingStart" ||
                    record.Name == "ThinkingStop" && record.Flag("Completed") && id == 151668)
                {
                    token.SelectedId = id;
                    token.Thinking ??= record;
                }
                if (record.Name == "TokenCandidate" && id is not null && token.Candidates.Count < 20)
                    token.Candidates[id.Value] = record;
                if (record.Name == "TokenText" && id is not null && token.Text.Count < 21)
                {
                    try { token.Text[id.Value] = (Convert.FromHexString(record.Get("Bytes")), record.Flag("Truncated")); }
                    catch (FormatException) { request.Truncated = true; }
                    if (record.Flag("Selected")) token.SelectedId = id;
                }
            }
        }
        else { request.Truncated = true; DiscardedDetails++; }
        while (Requests.Count > maxRequests || (EventCount > maxEvents && Requests.Count > 1))
        {
            var oldest = Requests[0];
            Requests.RemoveAt(0);
            EventCount -= oldest.Events.Count;
            if (oldest.Loading)
            {
                oldest.Events.Clear();
                oldest.Truncated = true;
                retainedLoads[(oldest.ProcessId, oldest.ActivityId)] = oldest;
            }
            foreach (var alias in activities.Where(p => p.Value == oldest).Select(p => p.Key).ToArray())
                activities.Remove(alias);
            EvictedRequests++;
        }
    }

    public void ClearCompleted()
    {
        var completed = Rows.Where(request => request.IsCompleted).ToHashSet();
        EventCount -= Requests.Where(completed.Contains).Sum(request => request.Events.Count);
        Requests.RemoveAll(completed.Contains);
        foreach (var key in activities.Where(pair => completed.Contains(pair.Value)).Select(pair => pair.Key).ToArray())
            activities.Remove(key);
        foreach (var key in retainedLoads.Where(pair => completed.Contains(pair.Value)).Select(pair => pair.Key).ToArray())
            retainedLoads.Remove(key);
        FileIo.RetainLoads(Rows.Where(request => request.Loading).Select(request => request.LoadStart)
            .OfType<TraceRecord>().ToArray());
    }

    public void EndSource()
    {
        foreach (var request in Rows) request.SourceEnded = true;
    }
}
