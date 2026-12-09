using System.Buffers.Binary;
using System.Globalization;

namespace TokenTrail.ModelMonitor;

public sealed record HeadValueRow(int Dimension, double Value);

public sealed class TextHeadCapture
{
    private readonly SortedDictionary<int, double> values = [];
    private int? dimensions;
    private bool malformed;
    private HeadValueRow[]? rows;
    public bool Seen { get; private set; }
    public TraceRecord? Start { get; private set; }
    public TraceRecord? Stop { get; private set; }
    public TraceRecord? Prefill { get; private set; }
    public TraceRecord? Apply { get; private set; }
    public PromptCapture Input { get; } = new("input text");
    public string Kind => Start?.Get("HeadKind") is { Length: > 0 } kind ? kind
        : dimensions == 1 || Stop?.Flag("ScalarAvailable") == true || Apply?.Flag("ScalarAvailable") == true
            ? "score" : dimensions == 1024 ? "embedding" : "";
    public int? Dimensions => Start?.Integer("OutputDimensions") ?? dimensions;
    public bool Complete => !malformed && Dimensions is int count && values.Count == count;
    public IReadOnlyList<HeadValueRow> Rows => rows ??= values.Select(pair => new HeadValueRow(pair.Key, pair.Value)).ToArray();
    public double? Scalar
    {
        get
        {
            if (Stop is not null && !Stop.Flag("Success")) return null;
            var summary = Stop ?? Apply;
            if (summary?.Flag("ScalarAvailable") == true && summary.Number("Scalar") is double scalar && double.IsFinite(scalar))
                return scalar;
            return !malformed && Dimensions == 1 && values.TryGetValue(0, out var value) ? value : null;
        }
    }
    public string Status => malformed ? "Inconsistent head output; do not treat these values as a complete result."
        : Stop is not null && !Stop.Flag("Success") ? "Head inference failed; no successful output is available. Inspect the error and phase details."
        : values.Count == 0 ? "Numerical output chunks not captured. Enable Token / head diagnostics (keyword 0x4, verbose level 5). A scalar may still be available in the summary."
        : $"{values.Count}/{Dimensions} output values captured. " +
          (Complete ? "Complete numerical output." : "Incomplete capture; missing dimensions are not filled with zeros.");

    public void Add(TraceRecord record)
    {
        Seen = true;
        switch (record.Name)
        {
            case "TextHeadStart":
                Start = record;
                if (record.Integer("OutputDimensions") is not (1 or 1024) ||
                    dimensions is not null && dimensions != record.Integer("OutputDimensions")) malformed = true;
                break;
            case "TextHeadStop": Stop = record; break;
            case "TextHeadPrefillStop": Prefill = record; break;
            case "TextHeadApplyStop": Apply = record; break;
            case "TextHeadInputChunk": Input.Add(record); break;
            case "TextHeadOutputChunk": AddOutput(record); break;
        }
    }

    private void AddOutput(TraceRecord record)
    {
        if (record.Integer("OutputDimensions") is not int count || count is not (1 or 1024) ||
            Dimensions is int previousCount && previousCount != count ||
            record.Integer("Offset") is not int offset || offset < 0 || offset >= count || offset % 256 != 0 ||
            record.Integer("Count") != Math.Min(256, count - offset) ||
            record.Get("Dtype") != "float64_le" || record.Get("Values").Length != Math.Min(256, count - offset) * 16)
        {
            malformed = true;
            return;
        }
        byte[] bytes;
        try { bytes = Convert.FromHexString(record.Get("Values")); }
        catch (FormatException) { malformed = true; return; }
        double[] chunk = new double[bytes.Length / sizeof(double)];
        for (int i = 0; i < chunk.Length; i++)
        {
            chunk[i] = BinaryPrimitives.ReadDoubleLittleEndian(bytes.AsSpan(i * sizeof(double)));
            if (!double.IsFinite(chunk[i]) ||
                values.TryGetValue(offset + i, out var previous) &&
                BitConverter.DoubleToInt64Bits(previous) != BitConverter.DoubleToInt64Bits(chunk[i]))
            {
                malformed = true;
                return;
            }
        }
        dimensions = count;
        for (int i = 0; i < chunk.Length; i++) values[offset + i] = chunk[i];
        rows = null;
    }

    public IReadOnlyList<DetailSection> DetailSections
    {
        get
        {
            var summary = Stop ?? Apply;
            List<DetailSection> sections =
            [
                new("Experimental head output",
                [
                    new("Warning", Start?.Get("Warning") is { Length: > 0 } warning ? warning
                        : "Experimental / untrained head. A score is not a trained reward or a probability."),
                    new("Capture", Status),
                    new("Scalar", Scalar?.ToString("G17", CultureInfo.InvariantCulture) ?? "(not captured / not applicable)"),
                    new("Source L2 norm", summary?.Flag("SourceNormAvailable") == true
                        ? summary.Get("SourceL2Norm") : "(not captured / unavailable)"),
                    new("Inference", Stop is null ? "Completion not captured."
                        : Stop.Flag("Success") ? "Succeeded; HTTP delivery is tracked separately." : $"Failed: {Stop.Get("Error")}")
                ])
            ];
            foreach (var (title, record) in new[] { ("Head configuration", Start), ("Prefill", Prefill),
                ("Head application", Apply), ("Inference completion", Stop) })
                if (record is not null)
                    sections.Add(new(title, record.Fields.Select(pair => new DetailField(pair.Key,
                        pair.Key == "InitializationSeed" && !record.Flag("InitializationSeedAvailable")
                            ? "not used (no sampler)" : record.DisplayValue(pair.Key))).ToArray()));
            return sections;
        }
    }
}
