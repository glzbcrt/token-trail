using System.Buffers.Binary;
using System.Globalization;

namespace TokenTrail.ModelMonitor.Tests;

public class TextHeadTests
{
    private static TraceRecord Record(string name, params (string Key, string Value)[] fields) =>
        new(DateTime.UtcNow, 0, 1, 1, Guid.Empty, Guid.Empty, name, fields.ToDictionary(pair => pair.Key, pair => pair.Value));

    private static TraceRecord Output(int dimensions, int offset, params double[] values)
    {
        byte[] bytes = new byte[values.Length * sizeof(double)];
        for (int i = 0; i < values.Length; i++)
            BinaryPrimitives.WriteDoubleLittleEndian(bytes.AsSpan(i * sizeof(double)), values[i]);
        return Record("TextHeadOutputChunk", ("OutputDimensions", $"{dimensions}"), ("Offset", $"{offset}"),
            ("Count", $"{values.Length}"), ("Dtype", "float64_le"), ("Values", Convert.ToHexString(bytes)));
    }

    [Fact]
    public void ReassemblesFullVectorOutOfOrderWithoutInventingGeneratedTokens()
    {
        var store = new TraceStore();
        var http = Guid.NewGuid();
        var head = Guid.NewGuid();
        foreach (int offset in new[] { 768, 256, 0, 512, 0 })
            store.Add(Output(1024, offset, Enumerable.Range(offset, 256).Select(i => i / 1024.0).ToArray())
                with { ActivityId = head, RelatedActivityId = http });
        store.Add(Record("TextHeadStart", ("HeadKind", "embedding"), ("OutputDimensions", "1024"),
            ("InputTokens", "3")) with { ActivityId = head, RelatedActivityId = http });
        store.Add(Record("TextHeadStop", ("Success", "True"), ("ElapsedMs", "12"))
            with { ActivityId = head, RelatedActivityId = http });
        store.EndSource();
        var request = Assert.Single(store.Requests);
        Assert.True(request.IsHead);
        Assert.False(request.IsScore);
        Assert.True(request.Head.Complete);
        Assert.Equal(1024, request.Head.Rows.Count);
        Assert.All(request.Head.Rows, row => Assert.Equal(row.Dimension / 1024.0, row.Value));
        Assert.Equal(3, request.PromptTokens);
        Assert.Equal(12, request.Duration);
        Assert.Equal("Head completed", request.Status);
        Assert.Null(request.OutputTokens);
        Assert.Null(request.FirstTokenMs);
        Assert.Empty(request.Tokens);
    }

    [Fact]
    public void MissingChunksRemainMissingAndCannotMasqueradeAsZeros()
    {
        var head = new TextHeadCapture();
        head.Add(Output(1024, 256, new double[256]));
        Assert.False(head.Complete);
        Assert.Equal(256, head.Rows.Count);
        Assert.Equal(256, head.Rows[0].Dimension);
        Assert.Equal(511, head.Rows[^1].Dimension);
        Assert.Contains("missing dimensions", head.Status);
    }

    [Theory]
    [InlineData("Offset", "1")]
    [InlineData("Offset", "-256")]
    [InlineData("OutputDimensions", "2147483647")]
    [InlineData("Count", "257")]
    [InlineData("Dtype", "float32_le")]
    [InlineData("Values", "BAD")]
    [InlineData("Values", "GG00000000000000")]
    public void InvalidOutputMetadataIsBoundedAndRejected(string field, string value)
    {
        var record = Output(1, 0, 1);
        var fields = record.Fields.ToDictionary();
        fields[field] = value;
        var head = new TextHeadCapture();
        head.Add(record with { Fields = fields });
        Assert.False(head.Complete);
        Assert.Empty(head.Rows);
        Assert.Contains("Inconsistent", head.Status);
    }

    [Fact]
    public void NonfiniteValuesAndConflictingDuplicatesAreNotTrusted()
    {
        foreach (double value in new[] { double.NaN, double.PositiveInfinity, double.NegativeInfinity })
        {
            var invalid = new TextHeadCapture();
            invalid.Add(Output(1, 0, value));
            Assert.Empty(invalid.Rows);
            Assert.Null(invalid.Scalar);
            Assert.False(invalid.Complete);
        }
        var conflict = new TextHeadCapture();
        conflict.Add(Output(1, 0, 0));
        conflict.Add(Output(1, 0, -0.0));
        Assert.False(conflict.Complete);
        Assert.Null(conflict.Scalar);
        Assert.Contains("Inconsistent", conflict.Status);
        var metadata = new TextHeadCapture();
        metadata.Add(Output(1, 0, 1));
        metadata.Add(Record("TextHeadStart", ("OutputDimensions", "1024")));
        Assert.False(metadata.Complete);
    }

    [Fact]
    public void ZeroScalarRequiresAvailabilityAndFailuresNeverBecomeAValidZero()
    {
        var head = new TextHeadCapture();
        head.Add(Record("TextHeadStop", ("Success", "True"), ("ScalarAvailable", "False"), ("Scalar", "0")));
        Assert.Null(head.Scalar);
        head.Add(Record("TextHeadStop", ("Success", "True"), ("ScalarAvailable", "True"), ("Scalar", "0")));
        Assert.Equal(0, head.Scalar);
        head.Add(Record("TextHeadStop", ("Success", "False"), ("ScalarAvailable", "False"), ("Scalar", "0")));
        Assert.Null(head.Scalar);
        Assert.Contains("Failed", head.DetailSections[0].Fields[^1].Value);
    }

    [Fact]
    public void HeadSummariesAndBoundedOutputsSurviveEventRetentionAndRejectedRoutesAreRecognized()
    {
        var store = new TraceStore(maxEvents: 1, maxEventsPerRequest: 1);
        var http = Guid.NewGuid();
        store.Add(Record("HttpRequestStart", ("Path", "/v1/score")) with { ActivityId = http });
        store.Add(Record("TextHeadStart", ("HeadKind", "score"), ("InputDimensions", "1024"),
            ("OutputDimensions", "1"), ("InitializationSeedAvailable", "True"), ("InitializationSeed", "42"))
            with { ActivityId = Guid.NewGuid(), RelatedActivityId = http });
        store.Add(Output(1, 0, -0.75) with { ActivityId = http });
        store.Add(Record("TextHeadStop", ("Success", "True"), ("ScalarAvailable", "True"),
            ("Scalar", (-0.75).ToString(CultureInfo.InvariantCulture))) with { ActivityId = http });
        var request = Assert.Single(store.Requests);
        Assert.True(request.Truncated);
        Assert.True(request.Head.Complete);
        Assert.Equal(-0.75, request.Head.Scalar);
        Assert.Contains("42", string.Join(" ", request.Head.DetailSections.SelectMany(section => section.Fields).Select(field => field.Value)));
        var rejected = new RequestTrace(Guid.NewGuid(), 1, DateTime.UtcNow)
        {
            HttpStart = Record("HttpRequestStart", ("Path", "/v1/embeddings"))
        };
        Assert.True(rejected.IsHead);
        Assert.False(rejected.Head.Seen);
        Assert.Empty(rejected.Tokens);
        Assert.Contains("No head configuration", rejected.Settings);
    }
}
