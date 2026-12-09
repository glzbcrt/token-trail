using System.IO;
using System.Globalization;

namespace TokenTrail.ModelMonitor.Tests;

public class TraceTests
{
    [Theory]
    [InlineData(0.0, "0.0")]
    [InlineData(1.0, "1.0")]
    [InlineData(0.125, "0.125")]
    [InlineData(0.90770957177528444, "0.9077")]
    [InlineData(0.968582497887389, "0.96858")]
    [InlineData(31.433012, "31.43301")]
    [InlineData(28.004036, "28.00403")]
    [InlineData(-28.004036, "-28.00403")]
    [InlineData(0.12345999, "0.12345")]
    [InlineData(0.000001, "0.0")]
    [InlineData(-0.000001, "0.0")]
    public void DecimalColumnsTruncateToAtMostFivePlacesWithoutRounding(double probability, string expected)
    {
        var converter = new DecimalDisplayConverter();
        Assert.Equal(expected, converter.Convert(probability, typeof(string), null!, CultureInfo.InvariantCulture));
    }

    [Fact]
    public void ProbabilityFormattingPreservesMissingValuesAndUsesTheDisplayCulture()
    {
        var converter = new DecimalDisplayConverter();
        Assert.Null(converter.Convert(null!, typeof(string), null!, CultureInfo.InvariantCulture));
        Assert.Equal("1,0", converter.Convert(1.0, typeof(string), null!, CultureInfo.GetCultureInfo("de-DE")));
    }

    [Theory]
    [InlineData(0UL, "0 B (0 bytes)")]
    [InlineData(999UL, "999 B (999 bytes)")]
    [InlineData(1000UL, "1 kB (1,000 bytes)")]
    [InlineData(1234567UL, "1.23 MB (1,234,567 bytes)")]
    [InlineData(999999UL, "1 MB (999,999 bytes)")]
    [InlineData(4294967295UL, "4.29 GB (4,294,967,295 bytes)")]
    [InlineData(ulong.MaxValue, "18446744073.71 GB (18,446,744,073,709,551,615 bytes)")]
    public void ByteSizesIncludeReadableUnitsAndExactGroupedBytes(ulong bytes, string expected)
    {
        Assert.Equal(expected, ByteSize.Format(bytes));
    }

    [Fact]
    public void DisplayFormatsSizesWithoutChangingRawDataOrTokenBytes()
    {
        var record = Event("TensorCopyStart", Guid.Empty, fields: [("Bytes", "1234567"), ("TensorName", "weights")]);
        Assert.Contains("Bytes=1.23 MB (1,234,567 bytes)", record.Details);
        Assert.Equal("1234567", record.Get("Bytes"));
        Assert.Equal("weights", record.DisplayValue("TensorName"));
        Assert.Equal("1234567", (record with { Name = "TokenText" }).DisplayValue("Bytes"));
        Assert.Equal("1234567", (record with { Name = "PromptChunk" }).DisplayValue("Bytes"));
        var read = Event("FileRead", Guid.Empty, fields: [("IOSize", "0x100000"), ("ByteOffset", "1234567")]);
        Assert.Equal("1.05 MB (1,048,576 bytes)", new FileOperation(read).RequestedSize);
        Assert.Equal("1234567", read.DisplayValue("ByteOffset"));
        Assert.Equal("", new FileOperation(Event("FileOpen", Guid.Empty)).RequestedSize);
    }

    private static TraceRecord Event(string name, Guid activity, Guid parent = default, int pid = 1,
        params (string Key, string Value)[] fields) =>
        new(DateTime.UtcNow, 1, pid, 1, activity, parent, name, fields.ToDictionary(p => p.Key, p => p.Value));

    [Fact]
    public void HttpParentCorrelatesInterleavedGenerationsAndErrors()
    {
        var store = new TraceStore();
        var http = Guid.NewGuid();
        var generation = Guid.NewGuid();
        var rejected = Guid.NewGuid();
        store.Add(Event("HttpRequestStart", http, fields: [("Method", "POST"), ("Path", "/v1/chat/completions")]));
        store.Add(Event("HttpRequestStart", rejected));
        store.Add(Event("GenerationStart", generation, http, fields: [("Seed", "7")]));
        store.Add(Event("HttpRequestStop", rejected, fields: [("StatusCode", "503")]));
        store.Add(Event("SamplingStop", generation, http, fields: [("OutputIndex", "0"), ("SelectedTokenId", "500")]));
        store.Add(Event("HttpRequestStop", http, fields: [("StatusCode", "200")]));
        Assert.Equal(2, store.Requests.Count);
        Assert.Equal("7", store.Requests[0].GenerationStart!.Get("Seed"));
        Assert.Equal(500, store.Requests[0].Tokens[0].SelectedId);
        Assert.Contains("503", store.Requests[1].Status);
    }

    [Fact]
    public void PartialAndOutOfOrderCaptureDoesNotInventMissingData()
    {
        var store = new TraceStore();
        var http = Guid.NewGuid();
        store.Add(Event("SamplingStop", Guid.NewGuid(), http, fields: [("OutputIndex", "3"), ("SelectedTokenId", "99")]));
        store.Add(Event("HttpRequestStart", http, fields: [("Method", "POST")]));
        store.EndSource();
        var request = Assert.Single(store.Requests);
        Assert.Equal("Incomplete", request.Status);
        Assert.Null(request.FirstTokenMs);
        Assert.Empty(request.Tokens[3].Candidates);
        Assert.Contains("HTTP completion missing", request.Warning);
    }

    [Fact]
    public void SelectedTokenOutsideTopTwentyAndPartialUtf8RemainVisible()
    {
        var store = new TraceStore();
        var generation = Guid.NewGuid();
        store.Add(Event("SamplingStop", generation, fields: [("OutputIndex", "0"), ("SelectedTokenId", "500"), ("SelectionSource", "reasoning_budget")]));
        store.Add(Event("TokenCandidate", generation, fields: [("OutputIndex", "0"), ("TokenId", "1"), ("Rank", "1"), ("SamplerApplied", "False")]));
        store.Add(Event("TokenText", generation, fields: [("OutputIndex", "0"), ("TokenId", "500"), ("Bytes", "4100F0"), ("Selected", "True")]));
        var token = store.Requests[0].Tokens[0];
        Assert.Contains("500", token.SelectionDetails);
        Assert.Contains("4100F0", token.SelectionDetails);
        Assert.StartsWith("A\\0", token.TokenText(500));
        Assert.Null(Assert.Single(token.Rows).SamplingProbability);
        Assert.DoesNotContain(token.Rows, row => row.Selected);
    }

    [Theory]
    [InlineData(1, false)]
    [InlineData(2, true)]
    [InlineData(500, true)]
    [InlineData(-1, false)]
    public void NonTopSelectionComparesActualSelectionWithRawRankOne(int selected, bool expected)
    {
        var store = new TraceStore();
        var generation = Guid.NewGuid();
        store.Add(Event("SamplingStop", generation, fields: [("OutputIndex", "0"), ("SelectedTokenId", $"{selected}")]));
        store.Add(Event("TokenCandidate", generation, fields: [("OutputIndex", "0"), ("TokenId", "1"), ("Rank", "1")]));
        Assert.Equal(expected, store.Requests[0].Tokens[0].IsNonTopSelection);
    }

    [Fact]
    public void NonTopSelectionWaitsForRankOneAndUpdatesAsLiveDiagnosticsArrive()
    {
        var store = new TraceStore();
        var generation = Guid.NewGuid();
        store.Add(Event("TokenCandidate", generation, fields: [("OutputIndex", "0"), ("TokenId", "2"), ("Rank", "2")]));
        var token = store.Requests[0].Tokens[0];
        Assert.False(token.IsNonTopSelection);
        store.Add(Event("SamplingStop", generation, fields: [("OutputIndex", "0"), ("SelectedTokenId", "2")]));
        Assert.False(token.IsNonTopSelection);
        store.Add(Event("TokenCandidate", generation, fields: [("OutputIndex", "0"), ("TokenId", "1"), ("Rank", "1")]));
        Assert.True(token.IsNonTopSelection);
        store.Add(Event("SamplingStop", generation, fields: [("OutputIndex", "0"), ("SelectedTokenId", "1")]));
        Assert.False(token.IsNonTopSelection);
    }

    private static TraceRecord Candidate(int rank, string? probability, bool applied = true) =>
        Event("TokenCandidate", Guid.Empty, fields:
            [("Rank", $"{rank}"), ("TokenId", $"{rank}"), ("RawProbability", "0.001"),
             ("SamplingProbability", probability ?? ""), ("SamplerApplied", $"{applied}")]);

    [Fact]
    public void CandidateIntervalsUseSamplingProbabilitiesInRawRankOrderWithoutRenormalizing()
    {
        var token = new TokenStep(0);
        foreach (var rank in new[] { 4, 2, 1, 3 })
            token.Candidates[rank] = Candidate(rank, rank switch { 1 => "0.25", 2 => "0.125", 3 => "0", _ => "0.0625" });
        var rows = token.Rows.ToArray();
        Assert.Equal(new int?[] { 1, 2, 3, 4 }, rows.Select(row => row.Rank));
        Assert.Equal(new double?[] { 0, 0.25, 0.375, 0.375 }, rows.Select(row => row.RangeStart));
        Assert.Equal(new double?[] { 0.25, 0.375, 0.375, 0.4375 }, rows.Select(row => row.RangeEnd));
        Assert.Equal(rows.Select(row => row.RangeEnd), rows.Select(row => row.Cdf));
        Assert.All(rows, row => Assert.Equal(0.001, row.RawProbability));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void MissingRankOrProbabilityDoesNotInventLaterIntervalsAndRecoversOnArrival(bool missingRank)
    {
        var token = new TokenStep(0);
        token.Candidates[1] = Candidate(1, "0.25");
        if (!missingRank) token.Candidates[2] = Candidate(2, null);
        token.Candidates[3] = Candidate(3, "0.125");
        Assert.Equal(0.25, token.Rows.First().Cdf);
        var incomplete = token.Rows.Last();
        Assert.Equal(0.125, incomplete.SamplingProbability);
        Assert.Null(incomplete.Cdf);
        Assert.Null(incomplete.RangeStart);
        Assert.Null(incomplete.RangeEnd);
        token.Candidates[2] = Candidate(2, "0.125");
        Assert.Equal(0.375, token.Rows.Last().RangeStart);
        Assert.Equal(0.5, token.Rows.Last().Cdf);
    }

    [Theory]
    [InlineData("-0.1")]
    [InlineData("1.1")]
    [InlineData("NaN")]
    [InlineData("Infinity")]
    public void InvalidProbabilitiesLeaveIntervalsUnavailable(string probability)
    {
        var token = new TokenStep(0);
        token.Candidates[1] = Candidate(1, probability);
        token.Candidates[2] = Candidate(2, "0.125");
        Assert.All(token.Rows, row =>
        {
            Assert.Null(row.Cdf);
            Assert.Null(row.RangeStart);
            Assert.Null(row.RangeEnd);
        });
    }

    [Fact]
    public void GreedyAndForcedSelectionsDistinguishDistributionFromRandomDraw()
    {
        var token = new TokenStep(0)
        {
            Sampling = Event("SamplingStop", Guid.Empty, fields: [("RandomDraw", "False"), ("UniformDraw", "0")])
        };
        token.Candidates[1] = Candidate(1, "1");
        token.Candidates[2] = Candidate(2, "0");
        Assert.Equal(0, token.Rows.First().RangeStart);
        Assert.Equal(1, token.Rows.First().Cdf);
        Assert.Equal(1, token.Rows.Last().RangeStart);
        Assert.Equal(1, token.Rows.Last().RangeEnd);
        Assert.Equal("Random draw (u): not used.", token.RandomDrawDetails);
        token.Candidates[1] = Candidate(1, "0", applied: false);
        token.Candidates[2] = Candidate(2, "0", applied: false);
        Assert.All(token.Rows, row =>
        {
            Assert.Null(row.SamplingProbability);
            Assert.Null(row.Cdf);
            Assert.Null(row.RangeStart);
            Assert.Null(row.RangeEnd);
        });
    }

    [Fact]
    public void RandomDrawLabelUsesCapturedUniformIncludingZeroAndNeverInventsMissingDraws()
    {
        var token = new TokenStep(0);
        Assert.Equal("Random draw (u): not captured.", token.RandomDrawDetails);
        token.Sampling = Event("SamplingStop", Guid.Empty, fields: [("RandomDraw", "True"), ("UniformDraw", "0.625")]);
        Assert.Equal("Random draw (u): 0.625", token.RandomDrawDetails);
        token.Sampling = Event("SamplingStop", Guid.Empty, fields: [("RandomDraw", "True"), ("UniformDraw", "0")]);
        Assert.Equal("Random draw (u): 0.0", token.RandomDrawDetails);
        token.Sampling = Event("SamplingStop", Guid.Empty, fields: [("UniformDraw", "0")]);
        Assert.Equal("Random draw (u): not captured.", token.RandomDrawDetails);
        token.Sampling = Event("SamplingStop", Guid.Empty, fields: [("RandomDraw", "True")]);
        Assert.Equal("Random draw (u): not captured.", token.RandomDrawDetails);
    }

    [Theory]
    [InlineData("0.52659268191340969", "0.52659")]
    [InlineData("0.9999999999999999", "0.99999")]
    [InlineData("0.0000001", "0.0")]
    public void RandomDrawLabelTruncatesWithoutChangingRecordedPrecision(string uniform, string expected)
    {
        var token = new TokenStep(0)
        {
            Sampling = Event("SamplingStop", Guid.Empty, fields: [("RandomDraw", "True"), ("UniformDraw", uniform)])
        };
        Assert.Equal($"Random draw (u): {expected}", token.RandomDrawDetails);
        Assert.Equal(uniform, token.Sampling.Get("UniformDraw"));
        Assert.Equal(uniform, Assert.Single(token.DetailSections.Single(section => section.Title == "Randomness")
            .Fields, field => field.Label == "Uniform").Value);
    }

    [Fact]
    public void RetentionEvictsWholeRequestsAndStillRecordsCompletionOfHugeRequest()
    {
        var store = new TraceStore(maxRequests: 2, maxEvents: 4, maxEventsPerRequest: 2);
        var first = Guid.NewGuid();
        store.Add(Event("HttpRequestStart", first));
        store.Add(Event("HttpRequestStart", Guid.NewGuid()));
        var last = Guid.NewGuid();
        store.Add(Event("HttpRequestStart", last));
        for (int i = 0; i < 10; i++)
            store.Add(Event("SamplingStop", last, fields: [("OutputIndex", $"{i}")]));
        store.Add(Event("HttpRequestStop", last, fields: [("StatusCode", "200")]));
        Assert.Equal(1, store.EvictedRequests);
        Assert.InRange(store.EventCount, 0, 4);
        Assert.True(store.Requests[^1].Truncated);
        Assert.Contains("200", store.Requests[^1].Status);
        Assert.Single(store.Requests[^1].Tokens);
    }

    [Fact]
    public void OlderGenerationOnlyTracesAndServerLifecycleHaveSeparateRows()
    {
        var store = new TraceStore();
        store.Add(Event("GenerationStart", Guid.NewGuid()));
        var load = Guid.NewGuid();
        store.Add(Event("TensorReadStart", load));
        Assert.Equal("LOAD", store.Requests[1].Method);
        store.Add(Event("ModelLoadStop", load, fields: [("Success", "False")]));
        store.EndSource();
        Assert.Equal(2, store.Requests.Count);
        Assert.Contains("HTTP start missing", store.Requests[0].Warning);
        Assert.Equal("LOAD", store.Requests[1].Method);
        Assert.Equal("Load failed", store.Requests[1].Status);
    }

    [Fact]
    public void ProcessesDoNotShareActivities()
    {
        var store = new TraceStore();
        var activity = Guid.NewGuid();
        store.Add(Event("HttpRequestStart", activity, pid: 1));
        store.Add(Event("HttpRequestStart", activity, pid: 2));
        Assert.Equal(2, store.Requests.Count);
    }

    [Fact]
    public void FileOperationsHaveIndependentBoundedRetentionAndDoNotCreateRequests()
    {
        var store = new TraceStore(maxFileOperations: 2);
        foreach (var name in new[] { "FileOpen", "FileWrite", "FileRead", "FileClose", "FileRead" })
            store.Add(Event(name, Guid.NewGuid(), fields: [("FileName", @"C:\model.bin")]) with { IsFileIo = true });
        Assert.Empty(store.Requests);
        Assert.Equal(0, store.EventCount);
        Assert.Equal(1, store.FileIo.Evicted);
        Assert.Equal(2, store.FileIo.Operations.Count);
        Assert.All(store.FileIo.Operations, operation => Assert.Equal("Read", operation.Operation));
        Assert.All(store.FileIo.Operations, operation => Assert.Null(operation.Offset));
    }

    [Fact]
    public void ModelFileHistorySurvivesUnrelatedIoAndCaptureCompletion()
    {
        var store = new TraceStore(maxFileOperations: 2);
        store.Add(Event("ModelLoadStart", Guid.NewGuid(), fields: [("WeightsPath", @"C:\models\model.safetensors")]));
        var read = Event("FileRead", Guid.Empty, fields: [("FileName", @"C:\models\model.safetensors")]) with { IsFileIo = true };
        store.Add(read);
        store.Add(read);
        store.Add(read);
        Assert.Equal(3, store.FileIo.ModelOperations.Count());
        for (int i = 0; i < 10; i++)
            store.Add(Event("FileRead", Guid.Empty, fields: [("FileName", @"C:\unrelated.log")]) with { IsFileIo = true });
        store.Add(Event("ModelLoadStop", Guid.NewGuid()));
        store.EndSource();
        Assert.Equal(2, store.FileIo.Operations.Count);
        Assert.Equal(3, store.FileIo.ModelOperations.Count());
        Assert.All(store.FileIo.ModelOperations, operation => Assert.Same(read, operation.Record));
    }

    [Fact]
    public void LateModelMetadataArchivesEachOperationOnce()
    {
        var store = new TraceStore(maxFileOperations: 3);
        var read = Event("FileRead", Guid.Empty, fields: [("FileName", @"C:\models\model.safetensors")]) with { IsFileIo = true };
        store.Add(read);
        store.Add(read);
        var metadata = Event("ModelLoadStart", Guid.NewGuid(), fields:
            [("WeightsPath", @"C:\models\model.safetensors"), ("WeightsNativePath", @"C:\models\model.safetensors")]);
        store.Add(metadata);
        store.Add(metadata);
        Assert.Equal(2, store.FileIo.ModelOperations.Count());
        for (int i = 0; i < 4; i++)
            store.Add(Event("FileRead", Guid.Empty, fields: [("FileName", @"C:\unrelated.log")]) with { IsFileIo = true });
        store.Add(metadata);
        store.Add(read);
        Assert.Equal(3, store.FileIo.ModelOperations.Count());
    }

    [Fact]
    public void LoadTimelineInterleavesFileOperationsWithoutInventingActivityCorrelation()
    {
        var store = new TraceStore();
        var activity = Guid.NewGuid();
        var open = Event("FileOpen", Guid.Empty, fields: [("FileName", @"\Device\Volume1\model.safetensors")])
            with { IsFileIo = true, RelativeMs = 0 };
        var read = Event("FileRead", Guid.NewGuid(), fields:
            [("FileName", @"\Device\Volume1\model.safetensors"), ("IOSize", "1048576"), ("ByteOffset", "4096")])
            with { IsFileIo = true, RelativeMs = 3 };
        store.Add(open);
        store.Add(read);
        store.Add(Event("ModelLoadStart", activity, fields:
            [("WeightsPath", @"C:\models\model.safetensors"), ("WeightsNativePath", @"\Device\Volume1\model.safetensors")])
            with { RelativeMs = 1 });
        store.Add(Event("TensorReadStart", activity, fields: [("TensorName", "model.embed_tokens.weight")])
            with { RelativeMs = 2 });
        store.Add(Event("TensorReadStop", activity) with { RelativeMs = 4 });
        store.Add(Event("ModelLoadStop", activity) with { RelativeMs = 5 });
        var load = Assert.Single(store.Requests);
        var timeline = store.EventsFor(load).ToArray();
        Assert.Equal(new[] { "FileOpen", "ModelLoadStart", "TensorReadStart", "FileRead", "TensorReadStop", "ModelLoadStop" },
            timeline.Select(record => record.Name));
        Assert.Same(read, timeline[3]);
        Assert.NotEqual(activity, read.ActivityId);
        Assert.Equal(Guid.Empty, read.RelatedActivityId);
        Assert.Equal("1.05 MB (1,048,576 bytes)", read.DisplayValue("IOSize"));
        Assert.DoesNotContain(load.Events, record => record.IsFileIo);
        store.Add(Event("HttpRequestStart", Guid.NewGuid()));
        Assert.DoesNotContain(store.EventsFor(store.Requests[^1]), record => record.IsFileIo);
    }

    [Fact]
    public void LoadTimelineMatchesOnlyItsOwnModelPathsAndKnownProcess()
    {
        var store = new TraceStore();
        foreach (var (pid, path) in new[] { (1, @"C:\one.safetensors"), (2, @"C:\one.safetensors"), (1, @"C:\two.safetensors") })
        {
            store.Add(Event("ModelLoadStart", Guid.NewGuid(), pid: pid, fields: [("WeightsPath", path)]));
            store.Add(Event("FileRead", Guid.Empty, pid: pid, fields: [("FileName", path)]) with { IsFileIo = true });
        }
        store.Add(Event("FileRead", Guid.Empty, pid: -1, fields: [("FileName", @"\\?\C:\one.safetensors")]) with { IsFileIo = true });
        var timeline = store.EventsFor(store.Requests[0]).Where(record => record.IsFileIo).ToArray();
        Assert.Equal(2, timeline.Length);
        Assert.All(timeline, record => Assert.True(record.ProcessId is 1 or -1));
        Assert.All(timeline, record => Assert.EndsWith("one.safetensors", record.Get("FileName")));
    }

    [Fact]
    public void LoadRowAndFileHistoryRemainAccessibleAfterRequestDetailEviction()
    {
        var store = new TraceStore(maxRequests: 1, maxFileOperations: 1);
        var activity = Guid.NewGuid();
        store.Add(Event("ModelLoadStart", activity, fields: [("WeightsPath", @"C:\model.safetensors")]));
        var load = Assert.Single(store.Requests);
        store.Add(Event("FileRead", Guid.Empty, fields: [("FileName", @"C:\model.safetensors")]) with { IsFileIo = true });
        store.Add(Event("HttpRequestStart", Guid.NewGuid()));
        store.Add(Event("FileRead", Guid.Empty, fields: [("FileName", @"C:\unrelated.log")]) with { IsFileIo = true });
        Assert.Null(Assert.Single(store.Requests).LoadStart);
        Assert.Contains(load, store.Rows);
        Assert.Equal(new[] { "ModelLoadStart", "FileRead" }, store.EventsFor(load).Select(record => record.Name));
        Assert.True(load.Truncated);
        store.Add(Event("ModelLoadStop", activity, fields: [("Success", "True")]));
        store.EndSource();
        Assert.Same(load, Assert.Single(store.Rows, row => row.Loading));
        Assert.Contains(store.EventsFor(load), record => record.Name == "ModelLoadStop");
        Assert.True(load.SourceEnded);
        Assert.True(store.EventCount <= 1);
    }

    [Fact]
    public void ModelFileFilteringMatchesCapturedAliasesAndSurvivesLoadRowEviction()
    {
        var store = new TraceStore(maxRequests: 1);
        foreach (var (pid, path) in new[]
        {
            (7, @"\\?\C:\Models\model.safetensors"),
            (7, @"\Device\HarddiskVolume42\models\model.safetensors"),
            (-1, @"\Device\HarddiskVolume42\models\model.safetensors"),
            (7, @"D:\Unrelated\model.safetensors"),
            (8, @"C:\Models\model.safetensors"),
            (7, "")
        })
            store.Add(Event("FileRead", Guid.Empty, pid: pid, fields: [("FileName", path)]) with { IsFileIo = true });
        Assert.Empty(store.FileIo.ModelOperations);
        store.Add(Event("ModelLoadStart", Guid.NewGuid(), pid: 7, fields:
            [("WeightsPath", @"c:\models\model.safetensors"),
             ("WeightsNativePath", @"\Device\HarddiskVolume42\models\model.safetensors")]));
        Assert.Equal(3, store.FileIo.ModelOperations.Count());
        store.Add(Event("HttpRequestStart", Guid.NewGuid(), pid: 7));
        Assert.Null(Assert.Single(store.Requests).LoadStart);
        Assert.Equal(3, store.FileIo.ModelOperations.Count());
    }

    [Theory]
    [InlineData(@"\\server\share\model.safetensors", @"\\?\UNC\server\share\model.safetensors", true)]
    [InlineData(@"C:\models\model.safetensors", @"\??\C:\models\model.safetensors", true)]
    [InlineData(@"C:\models\model.safetensors", @"C:\other\model.safetensors", false)]
    [InlineData(@"model.safetensors", @"model.safetensors", false)]
    public void ModelFileFilteringUsesFullPaths(string modelPath, string operationPath, bool matches)
    {
        var store = new TraceStore();
        store.Add(Event("ModelLoadStart", Guid.NewGuid(), fields: [("WeightsPath", modelPath)]));
        store.Add(Event("FileOpen", Guid.Empty, fields: [("FileName", operationPath)]) with { IsFileIo = true });
        Assert.Equal(matches ? 1 : 0, store.FileIo.ModelOperations.Count());
    }

    [Fact]
    public async Task InvalidFileIsReportedWithoutCrashing()
    {
        using var input = new TraceInput();
        input.OpenFile(Path.Combine(Path.GetTempPath(), Guid.NewGuid() + ".etl"));
        await input.Completion.WaitAsync(TimeSpan.FromSeconds(10));
        Assert.Contains("Capture failed", input.State);
    }

    [Fact]
    public async Task LiveCaptureCanStopOrReportPermissionFailure()
    {
        using var input = new TraceInput();
        input.StartLive(false, false, null);
        await Task.Delay(250);
        await Task.Run(input.Stop).WaitAsync(TimeSpan.FromSeconds(10));
        await input.Completion.WaitAsync(TimeSpan.FromSeconds(10));
        Assert.True(input.State == "Stopped." || input.State.StartsWith("Capture failed", StringComparison.Ordinal), input.State);
    }
}
