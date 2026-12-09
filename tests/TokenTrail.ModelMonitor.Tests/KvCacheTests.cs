using System.Text;

namespace TokenTrail.ModelMonitor.Tests;

public class KvCacheTests
{
    private static TraceRecord Record(string name, params (string Key, string Value)[] fields) =>
        new(DateTime.UtcNow, 0, 1, 1, Guid.Empty, Guid.Empty, name, fields.ToDictionary(pair => pair.Key, pair => pair.Value));

    private static TraceRecord Text(int position, byte[] bytes, bool prompt = true, int offset = 0, int? captured = null) =>
        Record(prompt ? "KvCachePromptTokenText" : "KvCacheGeneratedTokenText",
            ("Position", $"{position}"), ("TokenId", $"{100 + position}"), ("Representation", "tokenizer_bytes_nfc"),
            ("OriginalBytes", $"{captured ?? bytes.Length}"), ("CapturedBytes", $"{captured ?? bytes.Length}"),
            ("Offset", $"{offset}"), ("Bytes", Convert.ToHexString(bytes)), ("Truncated", "False"));

    private static TraceRecord Entry(int position, bool prompt = true) => Record("KvCacheEntryAdded",
        ("Position", $"{position}"), ("TokenId", $"{100 + position}"), ("Origin", prompt ? "prompt" : "generated"));

    private static TraceRecord Used(int query, int prompt, int reused) => Record("KvCacheUsed",
        ("QueryPosition", $"{query}"), ("FirstPosition", "0"), ("TokenCount", $"{(long)query + 1}"),
        ("PromptTokenCount", $"{prompt}"), ("GeneratedTokenCount", $"{(long)query + 1 - prompt}"),
        ("ReusedPrefixTokens", $"{reused}"), ("ReusedPromptTokens", $"{Math.Min(prompt, reused)}"));

    private static string Description(KvCacheTrace cache, TraceRecord record) =>
        string.Join("\n", cache.Describe(record).SelectMany(section => new[] { section.Title }
            .Concat(section.Fields.Select(field => $"{field.Label}: {field.Value}"))));

    [Fact]
    public void JoinsTokenBytesBeforeUtf8DecodingAndSeparatesGeneratedContext()
    {
        var cache = new KvCacheTrace();
        cache.Add(Text(2, [0x8C, 0x8D, 0, (byte)'B']));
        cache.Add(Text(0, [(byte)'A']));
        cache.Add(Text(1, [0xF0, 0x9F]));
        cache.Add(Text(3, Encoding.UTF8.GetBytes("\u00E9")));
        cache.Add(Text(4, [(byte)'C'], false));
        for (int position = 0; position < 5; position++) cache.Add(Entry(position, position < 4));
        Assert.Equal("A\U0001F30D\\0B\u00E9", cache.Text(0, 4, true).Text);
        Assert.StartsWith("Complete", cache.Text(0, 4, true).Status);
        Assert.Equal("C", cache.Text(4, 1, false).Text);
        Assert.Empty(cache.Text(4, 1, true).Text);
        var details = Description(cache, Used(4, 4, 4));
        Assert.Contains("A\U0001F30D\\0B\u00E9", details);
        Assert.Contains("Generated context read", details);
        Assert.Contains("[0, 4); 4 prompt/input tokens reused", details);
        Assert.Contains("NFC", details);
        Assert.Contains("not attention weights", details);
        Assert.Contains("Added cache entry", Description(cache, Entry(4, false)));
    }

    [Fact]
    public void MissingMiddleTokenNeverJoinsLaterTextAndLateMappingsRepairTheRange()
    {
        var cache = new KvCacheTrace();
        cache.Add(Text(0, [(byte)'A']));
        cache.Add(Text(2, [(byte)'C']));
        Assert.Equal("A", cache.Text(0, 3, true).Text);
        Assert.Contains("position: 1", cache.Text(0, 3, true).Status);
        int revision = cache.Revision;
        cache.Add(Text(1, [(byte)'B']));
        Assert.True(cache.Revision > revision);
        Assert.Equal("ABC", cache.Text(0, 3, true).Text);
        Assert.StartsWith("Complete", cache.Text(0, 3, true).Status);
        Assert.Contains("0x10", cache.Text(3, 1, false).Status);
        Assert.Contains("0x20", cache.Text(3, 1, true).Status);
    }

    [Fact]
    public void ReordersChunksAcceptsIdenticalDuplicatesAndRejectsConflictingBytesOrIdentity()
    {
        var cache = new KvCacheTrace();
        byte[] prefix = Enumerable.Repeat((byte)'A', 4096).ToArray();
        var tail = Text(0, [(byte)'Z'], offset: 4096, captured: 4097);
        cache.Add(tail);
        Assert.Empty(cache.Text(0, 1, true).Text);
        cache.Add(Text(0, prefix, captured: 4097));
        cache.Add(tail);
        Assert.Equal(new string('A', 4096) + "Z", cache.Text(0, 1, true).Text);
        cache.Add(Text(0, [(byte)'X'], offset: 4096, captured: 4097));
        Assert.Empty(cache.Text(0, 1, true).Text);
        Assert.Contains("inconsistent", cache.Text(0, 1, true).Status);
        var identity = new KvCacheTrace();
        identity.Add(Text(1, [(byte)'B']));
        identity.Add(Entry(1, false));
        Assert.Empty(identity.Text(1, 1, true).Text);
    }

    [Theory]
    [InlineData("Representation", "raw_prompt")]
    [InlineData("Offset", "1")]
    [InlineData("OriginalBytes", "0")]
    [InlineData("CapturedBytes", "262145")]
    [InlineData("Bytes", "ZZ")]
    [InlineData("Truncated", "True")]
    public void MalformedMappingsCannotProduceTrustedText(string field, string value)
    {
        var record = Text(0, [(byte)'A']);
        var fields = record.Fields.ToDictionary();
        fields[field] = value;
        var cache = new KvCacheTrace();
        cache.Add(record with { Fields = fields });
        Assert.Empty(cache.Text(0, 1, true).Text);
        Assert.Contains("Incomplete", cache.Text(0, 1, true).Status);
    }

    [Fact]
    public void TruncationAndCombinedMappingBudgetRemainExplicit()
    {
        var truncated = Text(0, [(byte)'A']);
        var fields = truncated.Fields.ToDictionary();
        fields["OriginalBytes"] = "2";
        fields["Truncated"] = "True";
        var cache = new KvCacheTrace();
        cache.Add(truncated with { Fields = fields });
        Assert.Equal("A", cache.Text(0, 1, true).Text);
        Assert.Contains("Incomplete", cache.Text(0, 1, true).Status);

        var bounded = new KvCacheTrace();
        bounded.Add(Text(0, new byte[4096], captured: 262144));
        bounded.Add(Text(1, [(byte)'B']));
        Assert.Empty(bounded.Text(1, 1, true).Text);
        Assert.Contains("262,144", bounded.Text(1, 1, true).Status);
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(40960)]
    [InlineData(int.MaxValue)]
    public void InvalidCacheUseRangesNeverReconstructText(int query)
    {
        var cache = new KvCacheTrace();
        cache.Add(Text(0, [(byte)'A']));
        Assert.Contains("Invalid cache-use ranges", Description(cache, Used(query, 1, 0)));
        Assert.Empty(cache.Text(query, int.MaxValue, true).Text);
    }

    [Fact]
    public void CacheMappingsSurviveEventRetentionWithoutInventingOutputTokens()
    {
        var store = new TraceStore(maxEvents: 1, maxEventsPerRequest: 1);
        var activity = Guid.NewGuid();
        foreach (var record in new[] { Entry(0), Text(0, [(byte)'A']), Used(0, 1, 0) })
            store.Add(record with { ActivityId = activity });
        var request = Assert.Single(store.Requests);
        Assert.True(request.Truncated);
        Assert.Empty(request.Tokens);
        Assert.Equal("A", request.Cache.Text(0, 1, true).Text);
        Assert.Contains("No earlier append was reused", Description(request.Cache, Used(0, 1, 0)));
    }

    [Theory]
    [InlineData(0, "Compute the missing suffix")]
    [InlineData(1, "Compute the missing suffix")]
    [InlineData(2, "Retained final normalized hidden state")]
    public void PrefixHitsReconstructOnlyTheReusedInputRangeWithoutAddedEntries(int reused, string source)
    {
        var store = new TraceStore(maxEvents: 1, maxEventsPerRequest: 1);
        var activity = Guid.NewGuid();
        var prefix = Record("KvCachePrefixReuse", ("PromptTokens", "2"), ("PreviousCacheTokens", "3"),
            ("ReusedTokens", $"{reused}"), ("ComputedTokens", $"{2 - reused}"),
            ("DiscardedTokens", $"{3 - reused}"), ("FirstPosition", "0"),
            ("Match", reused == 2 ? "full" : reused == 0 ? "miss" : "partial"));
        foreach (var record in new[] { prefix, Text(0, [(byte)'A']), Text(1, [(byte)'B']) })
            store.Add(record with { ActivityId = activity });
        var request = Assert.Single(store.Requests);
        Assert.True(request.Truncated);
        Assert.NotNull(request.Cache.PrefixReuse);
        Assert.Empty(request.Tokens);
        var description = Description(request.Cache, prefix);
        Assert.Contains($"{reused}/2 tokens reused", description);
        Assert.Contains(source, description);
        Assert.Equal("AB"[..reused], request.Cache.Text(0, reused, true).Text);
    }

    [Fact]
    public void InvalidPrefixRangesCannotFabricateAHit()
    {
        var prefix = Record("KvCachePrefixReuse", ("PromptTokens", "1"), ("PreviousCacheTokens", "1"),
            ("ReusedTokens", "2147483647"), ("ComputedTokens", "0"), ("DiscardedTokens", "0"), ("FirstPosition", "0"));
        Assert.Contains("Invalid prefix-cache ranges", Description(new(), prefix));
    }
}
