using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Documents;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Threading;
using Microsoft.Diagnostics.Tracing.Session;

namespace TokenTrail.ModelMonitor.Tests;

public class NativeTraceTests
{
    [UnmanagedFunctionPointer(CallingConvention.Cdecl, CharSet = CharSet.Unicode)]
    private delegate uint Capture(string path, ulong keywords, int repetitions);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl, CharSet = CharSet.Unicode)]
    private delegate uint CaptureFiles(string path);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl, CharSet = CharSet.Unicode)]
    private delegate uint NativePath(string path, [Out] byte[] output, nuint capacity);

    [Fact]
    public async Task ProductionProviderReplaysThroughReaderAndWpfNavigation()
    {
        await CheckLiveCaptureBuffers();
        var root = new DirectoryInfo(AppContext.BaseDirectory);
        while (root is not null && !File.Exists(Path.Combine(root.FullName, "src", "inference", "etw.c"))) root = root.Parent;
        Assert.NotNull(root);
        var directory = Directory.CreateTempSubdirectory("TokenTrailModelMonitorTests-").FullName;
        nint library = 0;
        try
        {
            var installer = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86),
                "Microsoft Visual Studio", "Installer", "vswhere.exe");
            var vs = await Run(installer, "-latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath", directory);
            var setup = Path.Combine(vs.Trim(), "VC", "Auxiliary", "Build", "vcvars64.bat");
            var fixture = Path.Combine(root.FullName, "tests", "TokenTrail.ModelMonitor.Tests", "NativeEtwFixture.c");
            var etw = Path.Combine(root.FullName, "src", "inference", "etw.c");
            await Run(Environment.GetEnvironmentVariable("ComSpec")!,
                $"/d /s /c \"call \"{setup}\" >nul && cl /nologo /std:c17 /W4 /WX /MD /LD /D_CRT_SECURE_NO_WARNINGS /I\"{Path.GetDirectoryName(etw)}\" \"{etw}\" \"{fixture}\" /Fe:fixture.dll /link advapi32.lib\"", directory);
            library = NativeLibrary.Load(Path.Combine(directory, "fixture.dll"));
            var weightsFile = Path.Combine(directory, "model-\u03B1.safetensors");
            await File.WriteAllBytesAsync(weightsFile, [0]);
            var nativePath = Marshal.GetDelegateForFunctionPointer<NativePath>(NativeLibrary.GetExport(library, "fixture_native_path"));
            byte[] nativeBytes = new byte[131072];
            Assert.Equal(0u, nativePath(weightsFile, nativeBytes, (nuint)nativeBytes.Length));
            var resolvedNative = System.Text.Encoding.UTF8.GetString(nativeBytes, 0, Array.IndexOf(nativeBytes, (byte)0));
            Assert.StartsWith(@"\Device\", resolvedNative);
            Assert.EndsWith("\\model-\u03B1.safetensors", resolvedNative);
            var capture = Marshal.GetDelegateForFunctionPointer<Capture>(NativeLibrary.GetExport(library, "capture_fixture"));
            var path = Path.Combine(directory, "capture.etl");
            Assert.Equal(0u, capture(path, 0x3F, 1));
            var records = await Read(path);
            var store = new TraceStore();
            foreach (var record in records) store.Add(record);
            store.EndSource();
            Assert.Equal(2, store.Requests.Count);
            var request = store.Requests[0];
            Assert.True(request.HttpStart is not null, string.Join("\n", records.Select(e => $"{e.Name}: {e.Details}")));
            Assert.Equal("/v1/chat/completions", request.Path);
            Assert.Equal("7", request.GenerationStart!.Get("Seed"));
            Assert.Equal(request.ActivityId, request.GenerationStart.RelatedActivityId);
            Assert.Equal("5", request.HttpStop!.Get("RequestBytes"));
            Assert.Equal("10", request.HttpStop.Get("ResponseBytes"));
            Assert.True(request.HttpStop.Flag("ResponseComplete"));
            Assert.Equal(20, request.Tokens[0].Candidates.Count);
            Assert.Equal("4100F0", request.Tokens[0].Bytes(500));
            Assert.Equal(512, request.Tokens[0].Text[11].Bytes.Length);
            Assert.True(request.Tokens[0].Text[11].Truncated);
            var prefix = "<|im_start|>user\n";
            Assert.True(request.Prompt.Complete);
            Assert.Equal(prefix + new string('A', 4095 - prefix.Length) + "\U0001F30D\0Z", request.Prompt.Text);
            Assert.Contains("404", store.Requests[1].Status);
            var loadPath = Path.Combine(directory, "load.etl");
            Assert.Equal(0u, capture(loadPath, 0x1, 1));
            var loadRecords = await Read(loadPath);
            var loadStore = new TraceStore();
            foreach (var record in loadRecords) loadStore.Add(record);
            var load = Assert.Single(loadStore.Requests);
            Assert.Equal(Path.GetFullPath("models\\..\\models\\weights-\u03B1\\model.safetensors"), load.Path);
            Assert.Equal(load.Path, load.LoadStart!.Get("WeightsPath"));
            Assert.Equal(@"\Device\FixtureVolume\model.safetensors", load.LoadStart.Get("WeightsNativePath"));
            Assert.Equal(load.ActivityId, load.LoadStop!.ActivityId);
            var filePath = Path.Combine(directory, "files.etl");
            var captureFiles = Marshal.GetDelegateForFunctionPointer<CaptureFiles>(NativeLibrary.GetExport(library, "capture_file_fixture"));
            Assert.Equal(0u, captureFiles(filePath));
            StampFileSchema(filePath);
            var fileRecords = await Read(filePath);
            var fileStore = new TraceStore();
            foreach (var record in fileRecords) fileStore.Add(record);
            Assert.Empty(fileStore.Requests);
            Assert.Equal(10, fileStore.FileIo.Operations.Count);
            var operations = fileStore.FileIo.Operations.ToArray();
            Assert.All(fileRecords, record => Assert.True(record.IsFileIo));
            Assert.Equal(Environment.ProcessId, operations[0].Record.ProcessId);
            Assert.Equal(@"\Device\FixtureVolume\model.safetensors", operations[0].Path);
            Assert.Equal(0xFEDCBA98UL, operations[0].RequestedBytes);
            Assert.Equal(0x123456789ABCDEF0UL, operations[0].Offset);
            Assert.Equal("Open/create", operations[1].Operation);
            Assert.Equal("C:\\fixture\\weights-\u03B1.bin", operations[1].Path);
            Assert.Equal(operations[1].Path, operations[2].Path);
            Assert.Equal(ulong.MaxValue - 15, operations[2].Offset);
            Assert.Equal(4096UL, operations[2].RequestedBytes);
            Assert.Equal("(path not captured)", operations[3].Path);
            Assert.Equal("(path not captured)", operations[4].Path);
            Assert.Equal("(path not captured)", operations[5].Path);
            Assert.Equal("Unknown", operations[6].Process);
            Assert.Equal("(path not captured)", operations[7].Path);
            Assert.Equal(50UL, operations[7].Offset);
            Assert.True(operations[7].RequestedBytes == 128UL, operations[7].Record.Details);
            Assert.Equal(@"C:\fixture\classic.bin", operations[8].Path);
            Assert.Equal("Windows kernel (classic)", operations[8].Source);
            Assert.Equal(operations[8].Path, operations[9].Path);
            Assert.Equal(0xFEDCBA9876543210UL, operations[9].Offset);
            Assert.Equal(0x87654321UL, operations[9].RequestedBytes);
            var captureHeads = Marshal.GetDelegateForFunctionPointer<Capture>(NativeLibrary.GetExport(library, "capture_head_fixture"));
            var headPath = Path.Combine(directory, "heads.etl");
            Assert.Equal(0u, captureHeads(headPath, 0x3F, 1));
            var headRecords = await Read(headPath);
            var heads = new TraceStore();
            foreach (var record in headRecords) heads.Add(record);
            heads.EndSource();
            Assert.Equal(4, heads.Requests.Count);
            var embedding = heads.Requests[0];
            Assert.True(embedding.Head.Complete);
            Assert.Equal(1024, embedding.Head.Rows.Count);
            Assert.All(embedding.Head.Rows, row => Assert.Equal((row.Dimension - 512) / 1024.0, row.Value));
            Assert.Equal(new string('A', 4095) + "\U0001F30D\0Z", embedding.Head.Input.Text);
            Assert.True(embedding.Head.Input.Complete);
            Assert.Equal(4, embedding.Events.Count(record => record.Name == "TextHeadOutputChunk"));
            Assert.Equal("1024", embedding.Head.Start!.Get("InputDimensions"));
            Assert.False(embedding.Head.Start.Flag("InitializationSeedAvailable"));
            var score = heads.Requests[1];
            Assert.Equal(-0.75, score.Head.Scalar);
            Assert.Equal("42", score.Head.Start!.Get("InitializationSeed"));
            Assert.True(score.Head.Start.Flag("InitializationSeedAvailable"));
            Assert.Equal("splitmix64_uniform_f32", score.Head.Start.Get("WeightInitialization"));
            Assert.False(score.Head.Start.Flag("SamplerApplied"));
            Assert.False(score.Head.Start.Flag("VocabularyProjectionApplied"));
            Assert.False(heads.Requests[2].Head.Prefill!.Flag("Success"));
            Assert.False(heads.Requests[2].Head.Stop!.Flag("CacheTokensAvailable"));
            Assert.Null(heads.Requests[2].Head.Apply);
            Assert.False(heads.Requests[3].Head.Apply!.Flag("Success"));
            Assert.All(heads.Requests.Skip(2), request =>
            {
                Assert.False(request.Head.Stop!.Flag("Success"));
                Assert.False(request.Head.Stop.Flag("ScalarAvailable"));
                Assert.Null(request.Head.Scalar);
                Assert.Empty(request.Head.Rows);
                Assert.Contains("fixture", request.Head.Stop.Get("Error"));
            });
            Assert.All(heads.Requests, request =>
            {
                Assert.Empty(request.Tokens);
                Assert.Null(request.GenerationStart);
                Assert.Null(request.FirstTokenMs);
                Assert.Null(request.OutputTokens);
                Assert.All(request.Events.Where(record => record.Name.StartsWith("TextHead")), record =>
                {
                    Assert.Equal(request.ActivityId, record.RelatedActivityId);
                    Assert.NotEqual(request.ActivityId, record.ActivityId);
                    Assert.Equal(request.Head.Start!.ActivityId, record.ActivityId);
                });
            });
            foreach (ulong mask in new ulong[] { 0xB, 0x2, 0x2B, 0x4 })
            {
                var filteredPath = Path.Combine(directory, $"heads-{mask:X}.etl");
                Assert.Equal(0u, captureHeads(filteredPath, mask, 1));
                var filteredRecords = await Read(filteredPath);
                Assert.Equal(4, filteredRecords.Count(record => record.Name == "TextHeadStop"));
                Assert.Equal(mask == 0x4 ? 5 : 0, filteredRecords.Count(record => record.Name == "TextHeadOutputChunk"));
                Assert.Equal(mask == 0x2B ? 5 : 0, filteredRecords.Count(record => record.Name == "TextHeadInputChunk"));
                if (mask == 0x2)
                {
                    Assert.DoesNotContain(filteredRecords, record => record.Name.StartsWith("Http"));
                    var summaries = new TraceStore();
                    foreach (var record in filteredRecords) summaries.Add(record);
                    summaries.EndSource();
                    Assert.Equal(4, summaries.Requests.Count);
                    Assert.Equal(-0.75, summaries.Requests[1].Head.Scalar);
                    Assert.Equal("Head completed", summaries.Requests[1].Status);
                    Assert.All(summaries.Requests, request => Assert.NotEqual(Guid.Empty, request.Head.Start!.RelatedActivityId));
                }
            }
            var captureCache = Marshal.GetDelegateForFunctionPointer<Capture>(NativeLibrary.GetExport(library, "capture_cache_fixture"));
            var cachePath = Path.Combine(directory, "cache.etl");
            Assert.Equal(0u, captureCache(cachePath, 0x3E, 1));
            var cacheRecords = await Read(cachePath);
            var caches = new TraceStore();
            foreach (var record in cacheRecords) caches.Add(record);
            caches.EndSource();
            Assert.Equal(3, caches.Requests.Count);
            Assert.Equal(7, cacheRecords.Count(record => record.Name == "KvCacheEntryAdded"));
            Assert.Equal(7, cacheRecords.Count(record => record.Name == "KvCacheUsed"));
            var generationCache = caches.Requests[0];
            Assert.Equal("A\U0001F30D\\0B\u00E9", generationCache.Cache.Text(0, 4, true).Text);
            Assert.Equal("A\U0001F30D\0Be\u0301", generationCache.Prompt.Text);
            Assert.Equal("CD", generationCache.Cache.Text(4, 2, false).Text);
            var lastUse = generationCache.Events.Last(record => record.Name == "KvCacheUsed");
            foreach (var (key, value) in new[]
            {
                ("QueryPosition", "5"), ("QueryTokenId", "501"), ("Phase", "decode"), ("FirstPosition", "0"),
                ("TokenCount", "6"), ("PromptTokenCount", "4"), ("GeneratedTokenCount", "2"),
                ("ReusedPrefixTokens", "5"), ("ReusedPromptTokens", "4"), ("NewSpanTokens", "1"),
                ("AppendFirstPosition", "5"), ("AppendTokenCount", "1"), ("CacheTokensAfter", "6"),
                ("VisibleKvBytes", "1376256"), ("Layers", "28"), ("Observation", "completed_append_all_layers")
            }) Assert.Equal(value, lastUse.Get(key));
            Assert.False(lastUse.Flag("CrossRequestReuse"));
            Assert.All(generationCache.Events.Where(record => record.Name == "KvCacheEntryAdded"), record =>
            {
                Assert.Equal(record.Integer("Position") < 4 ? "prompt" : "generated", record.Get("Origin"));
                Assert.Equal("229376", record.Get("EntryBytes"));
                Assert.Equal("FP32", record.Get("Dtype"));
                Assert.InRange(record.Integer("Position")!.Value, 0, 5);
            });
            Assert.Equal("X", caches.Requests[1].Cache.Text(0, 1, true).Text);
            var headUse = Assert.Single(caches.Requests[1].Events, record => record.Name == "KvCacheUsed");
            Assert.Equal("0", headUse.Get("ReusedPrefixTokens"));
            Assert.Equal("1", headUse.Get("PromptTokenCount"));
            Assert.DoesNotContain(caches.Requests[2].Events, record => record.Name.StartsWith("KvCache"));
            foreach (var requestWithCache in caches.Requests.Take(2))
                Assert.All(requestWithCache.Events.Where(record => record.Name.StartsWith("KvCache")), record =>
                    Assert.Equal(requestWithCache.ActivityId, record.RelatedActivityId));
            foreach (ulong mask in new ulong[] { 0xE, 0x2E, 0x1E, 0xA })
            {
                var filteredPath = Path.Combine(directory, $"cache-{mask:X}.etl");
                Assert.Equal(0u, captureCache(filteredPath, mask, 1));
                var filteredRecords = await Read(filteredPath);
                Assert.Equal(mask == 0xA ? 0 : 7, filteredRecords.Count(record => record.Name == "KvCacheEntryAdded"));
                Assert.Equal(mask == 0xA ? 0 : 7, filteredRecords.Count(record => record.Name == "KvCacheUsed"));
                Assert.Equal(mask == 0x2E ? 5 : 0, filteredRecords.Count(record => record.Name == "KvCachePromptTokenText"));
                Assert.Equal(mask == 0x1E ? 2 : 0, filteredRecords.Count(record => record.Name == "KvCacheGeneratedTokenText"));
            }
            var capturePrefix = Marshal.GetDelegateForFunctionPointer<Capture>(NativeLibrary.GetExport(library, "capture_prefix_fixture"));
            var prefixPath = Path.Combine(directory, "prefix.etl");
            Assert.Equal(0u, capturePrefix(prefixPath, 0x3E, 1));
            var prefixRecords = await Read(prefixPath);
            var prefixes = new TraceStore();
            foreach (var record in prefixRecords) prefixes.Add(record);
            Assert.Equal(3, prefixes.Requests.Count);
            Assert.Equal(new[] { "full", "partial", "miss" },
                prefixes.Requests.Select(request => request.Cache.PrefixReuse!.Get("Match")));
            for (int index = 0; index < 3; index++)
            {
                var requestWithPrefix = prefixes.Requests[index];
                Assert.Equal("ABCD", requestWithPrefix.Cache.Text(0, 4, true).Text);
                var added = requestWithPrefix.Events.Where(record => record.Name == "KvCacheEntryAdded").ToArray();
                Assert.Equal(index * 2, added.Length);
                Assert.Equal($"{4 - index * 2}", requestWithPrefix.GenerationStop!.Get("PrefixReusedTokens"));
                Assert.All(requestWithPrefix.Events.Where(record => record.Name == "KvCacheUsed"), record =>
                {
                    Assert.Equal("prefill", record.Get("Phase"));
                    Assert.Equal(index == 1, record.Flag("CrossRequestReuse"));
                    Assert.Equal(index == 1 ? "2" : "0", record.Get("CrossRequestReusedTokens"));
                });
            }
            var prefixSummaryPath = Path.Combine(directory, "prefix-summary.etl");
            Assert.Equal(0u, capturePrefix(prefixSummaryPath, 0xA, 1));
            var prefixSummaries = await Read(prefixSummaryPath);
            Assert.Equal(3, prefixSummaries.Count(record => record.Name == "KvCachePrefixReuse"));
            Assert.DoesNotContain(prefixSummaries, record => record.Name is "KvCacheEntryAdded" or "KvCacheUsed");
            var captureDecisions = Marshal.GetDelegateForFunctionPointer<Capture>(
                NativeLibrary.GetExport(library, "capture_decision_fixture"));
            var decisionsPath = Path.Combine(directory, "decisions.etl");
            Assert.Equal(0u, captureDecisions(decisionsPath, 0x3F, 1));
            var decisionRecords = await Read(decisionsPath);
            var decisions = new TraceStore(maxEventsPerRequest: 1);
            foreach (var record in decisionRecords) decisions.Add(record);
            decisions.EndSource();
            Assert.Equal(2, decisions.Requests.Count);
            var decision = decisions.Requests[0];
            Assert.True(decision.IsDecision);
            Assert.False(decision.IsHead);
            Assert.Empty(decision.Tokens);
            Assert.Null(decision.FirstTokenMs);
            Assert.Null(decision.OutputTokens);
            Assert.Equal("input\0", decision.Decisions.Input.Text);
            Assert.True(decision.Decisions.Input.Complete);
            Assert.Equal(4, decision.Decisions.Questions.Count);
            Assert.False(decision.Decisions.Start!.Flag("SamplerApplied"));
            Assert.True(decision.Decisions.Start.Flag("VocabularyProjectionApplied"));
            foreach (var question in decision.Decisions.Questions.Values)
            {
                Assert.Equal(((char)('A' + question.Index)) + "Z", question.Cache.Text(0, 2, true).Text);
                Assert.True(question.Definition.Complete);
                Assert.True(question.Prompt.Complete);
                Assert.Equal(question.Index == 3 ? 0 : 2, question.Candidates.Count);
                Assert.Equal(question.Index != 3, question.Stop!.Flag("ValueAvailable"));
                Assert.Equal(decision.ActivityId, question.Start!.RelatedActivityId);
                Assert.NotEqual(decision.Decisions.Start.ActivityId, question.Start.ActivityId);
            }
            Assert.True(decisions.Requests[1].Decisions.Stop!.Flag("Cancelled"));
            Assert.Empty(decisions.Requests[1].Decisions.Questions);
            foreach (ulong mask in new ulong[] { 0xA, 0xE, 0x2A })
            {
                var restricted = Path.Combine(directory, $"decisions-{mask:X}.etl");
                Assert.Equal(0u, captureDecisions(restricted, mask, 1));
                var restrictedRecords = await Read(restricted);
                Assert.Contains(restrictedRecords, record => record.Name == "DecisionStart");
                Assert.Equal((mask & 4) != 0, restrictedRecords.Any(record => record.Name == "DecisionCandidate"));
                Assert.Equal((mask & 0x20) != 0, restrictedRecords.Any(record => record.Name == "DecisionTextChunk"));
                Assert.DoesNotContain(restrictedRecords.Where(record => record.Name != "DecisionTextChunk"),
                    record => record.Details.Contains("sensitive", StringComparison.Ordinal));
            }
            await CheckWindow(path, filePath, loadRecords, headPath, cacheRecords, prefixRecords, decisionRecords);

            var summary = Path.Combine(directory, "summary.etl");
            Assert.Equal(0u, capture(summary, 0xB, 1));
            var summaryEvents = await Read(summary);
            Assert.Contains(summaryEvents, e => e.Name == "GenerationStart");
            Assert.DoesNotContain(summaryEvents, e => e.Name is "TokenText" or "SamplingStop" or "TokenCandidate" or "PromptChunk");

            var promptOnly = Path.Combine(directory, "prompt-summary.etl");
            Assert.Equal(0u, capture(promptOnly, 0x2B, 1));
            var promptEvents = await Read(promptOnly);
            Assert.Equal(2, promptEvents.Count(e => e.Name == "PromptChunk"));
            Assert.DoesNotContain(promptEvents, e => e.Name is "SamplingStop" or "TokenCandidate");

            var large = Path.Combine(directory, "backpressure.etl");
            Assert.Equal(0u, capture(large, 0x1F, 200));
            using var blocked = new TraceInput(queueCapacity: 4096);
            blocked.OpenFile(large);
            var deadline = DateTime.UtcNow.AddSeconds(10);
            while (blocked.Records.Count < 4096 && !blocked.Completion.IsCompleted && DateTime.UtcNow < deadline)
                await Task.Delay(20);
            Assert.Equal(4096, blocked.Records.Count);
            Assert.False(blocked.Completion.IsCompleted);
            await Task.Run(blocked.Stop).WaitAsync(TimeSpan.FromSeconds(10));
            await blocked.Completion.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal("Stopped.", blocked.State);
        }
        finally
        {
            if (library != 0) NativeLibrary.Free(library);
            Directory.Delete(directory, true);
        }
    }

    private static async Task CheckLiveCaptureBuffers()
    {
        var path = Path.Combine(Path.GetTempPath(), $"token-trail-buffers-{Guid.NewGuid():N}.etl");
        try
        {
            using var input = new TraceInput(bufferSizeMB: 128, queueCapacity: 32);
            input.StartLive(details: false, text: false, savePath: path);
            var deadline = DateTime.UtcNow.AddSeconds(10);
            while (input.State == "Starting..." && DateTime.UtcNow < deadline)
                await Task.Delay(20);
            Assert.StartsWith("Capturing live;", input.State);
            foreach (var name in new[] { "liveSession", "fileSession" })
            {
                var session = Assert.IsType<TraceEventSession>(typeof(TraceInput)
                    .GetField(name, System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!
                    .GetValue(input));
                using var attached = new TraceEventSession(session.SessionName, TraceEventSessionOptions.Attach)
                    { StopOnDispose = false };
                Assert.True(attached.BufferSizeMB >= 128,
                    $"{name} has only {attached.BufferSizeMB} MiB of ETW buffers.");
            }
            await Task.Run(input.Stop).WaitAsync(TimeSpan.FromSeconds(10));
            await input.Completion.WaitAsync(TimeSpan.FromSeconds(10));
            Assert.Equal("Stopped.", input.State);
            Assert.True(File.Exists(path));
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static async Task<List<TraceRecord>> Read(string path)
    {
        using var input = new TraceInput();
        input.OpenFile(path);
        List<TraceRecord> records = [];
        await foreach (var record in input.Records.ReadAllAsync()) records.Add(record);
        await input.Completion.WaitAsync(TimeSpan.FromSeconds(15));
        Assert.Equal("File loaded.", input.State);
        return records;
    }

    private static void StampFileSchema(string path)
    {
        // Emit under an unprivileged test GUID, then identify the synthetic
        // payloads with the Windows schema offline. No OS provider is enabled.
        var fixture = new Guid("584247e8-2926-4d58-a73f-3e356a24c522").ToByteArray();
        var windows = new Guid("edd08927-9cc4-4e65-b970-c2560fb5c289").ToByteArray();
        var bytes = File.ReadAllBytes(path);
        var replacements = 0;
        for (int i = 0; i <= bytes.Length - fixture.Length; i++)
        {
            if (!bytes.AsSpan(i, fixture.Length).SequenceEqual(fixture)) continue;
            windows.CopyTo(bytes, i);
            replacements++;
            i += fixture.Length - 1;
        }
        Assert.True(replacements >= 12);
        File.WriteAllBytes(path, bytes);
    }

    private static Task CheckWindow(string path, string filePath, IReadOnlyList<TraceRecord> modelRecords, string headPath,
        IReadOnlyList<TraceRecord> cacheRecords, IReadOnlyList<TraceRecord> prefixRecords,
        IReadOnlyList<TraceRecord> decisionRecords)
    {
        var result = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var thread = new Thread(() =>
        {
            MainWindow? window = null;
            try
            {
                var app = new App();
                app.InitializeComponent();
                window = new MainWindow();
                Assert.Equal(WindowState.Maximized, window.WindowState);
                Assert.True(window.ShowActivated);
                window.WindowState = WindowState.Normal;
                window.ShowActivated = false;
                window.Show();
                Pump();
                Assert.Equal("Token Trail - Model Monitor", window.Title);
                Assert.NotNull(window.Icon);
                Assert.Null(window.FindName("MonitorTitle"));
                Assert.Null(window.FindName("BlackTheme"));
                Assert.Null(window.FindName("WhiteTheme"));
                Assert.False(((MenuItem)window.FindName("RecordFile")).IsChecked);
                Assert.False(((MenuItem)window.FindName("CaptureFileIo")).IsChecked);
                foreach (var name in new[] { "Detailed", "TokenText", "CapturePrompt" })
                    Assert.True(((MenuItem)window.FindName(name)).IsChecked);
                Assert.Equal(Color.FromRgb(243, 244, 246), ((SolidColorBrush)window.Background).Color);
                var logo = (Image)window.FindName("BrandLogo");
                Assert.Equal(Colors.Transparent, ((SolidColorBrush)((Border)logo.Parent).Background).Color);
                var bitmap = Assert.IsAssignableFrom<System.Windows.Media.Imaging.BitmapSource>(logo.Source);
                Assert.True(bitmap.PixelWidth > 0 && bitmap.PixelHeight > 0);
                Assert.InRange(Math.Abs(logo.ActualWidth / logo.ActualHeight -
                    (double)bitmap.PixelWidth / bitmap.PixelHeight), 0, 0.01);
                var helpButton = (Button)window.FindName("HelpButton");
                Assert.True(helpButton.TranslatePoint(new Point(), window).X >
                    logo.TranslatePoint(new Point(logo.ActualWidth, 0), window).X);
                CheckCaptureToolbar(window);
                CheckGlobalEventFilter(window);
                CheckTokenSamplingWindow(window);
                var prepareHelp = typeof(MainWindow).GetMethod("PrepareHelpPage",
                    System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic)!;
                var helpPath = Assert.IsType<string>(prepareHelp.Invoke(null, null));
                Assert.True(File.Exists(helpPath));
                Assert.Equal(".html", Path.GetExtension(helpPath));
                using var helpResource = Application.GetResourceStream(new Uri(
                    "pack://application:,,,/TokenTrail.ModelMonitor;component/Help/etw.html")).Stream;
                using var helpBytes = new MemoryStream();
                helpResource.CopyTo(helpBytes);
                Assert.Equal(helpBytes.ToArray(), File.ReadAllBytes(helpPath));
                var helpContent = File.ReadAllText(helpPath);
                Assert.Contains("TokenTrail.Engine", helpContent);
                Assert.Contains("Reading the values correctly", helpContent);
                Assert.Contains("id=\"source-data\"", helpContent);
                Assert.Contains("data-event=\"TokenCandidate\"", helpContent);
                Assert.Contains("aria-label=\"Components and guides\"", helpContent);
                File.WriteAllText(helpPath, "stale cached help");
                Assert.Equal(helpPath, prepareHelp.Invoke(null, null));
                Assert.Equal(helpBytes.ToArray(), File.ReadAllBytes(helpPath));
                var input = new TraceInput();
                typeof(MainWindow).GetMethod("Begin", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!
                    .Invoke(window, [input]);
                Assert.False(((MenuItem)window.FindName("RecordFile")).IsEnabled);
                Assert.False(((MenuItem)window.FindName("CapturePrompt")).IsEnabled);
                input.OpenFile(path);
                var deadline = DateTime.UtcNow.AddSeconds(15);
                var requests = (DataGrid)window.FindName("RequestsGrid");
                while (requests.Items.Count < 2 && DateTime.UtcNow < deadline)
                {
                    Pump();
                    Thread.Sleep(20);
                }
                Assert.Equal(2, requests.Items.Count);
                requests.SelectedIndex = 0;
                var tokens = (ListBox)window.FindName("TokensList");
                Assert.Single(tokens.Items.Cast<object>());
                tokens.SelectedIndex = -1;
                tokens.SelectedIndex = 0;
                Pump();
                var tokenTile = (ListBoxItem)tokens.ItemContainerGenerator.ContainerFromIndex(0);
                var highlightedChrome = (Border)tokenTile.Template.FindName("Chrome", tokenTile);
                Assert.Equal(Color.FromRgb(255, 244, 204), ((SolidColorBrush)highlightedChrome.Background).Color);
                tokens.SelectedIndex = -1;
                Pump();
                Assert.Equal(Color.FromRgb(255, 244, 204), ((SolidColorBrush)highlightedChrome.Background).Color);
                tokens.SelectedIndex = 0;
                var rows = (DataGrid)window.FindName("CandidatesGrid");
                Assert.Equal(20, rows.Items.Count);
                Pump();
                var candidateRow = (DataGridRow)rows.ItemContainerGenerator.ContainerFromIndex(0);
                foreach (var column in rows.Columns.Take(2))
                {
                    var content = column.GetCellContent(candidateRow);
                    Assert.NotNull(content);
                    var center = content.TranslatePoint(new Point(0, content.ActualHeight / 2), candidateRow).Y;
                    Assert.InRange(Math.Abs(center - candidateRow.ActualHeight / 2), 0, 1);
                }
                var details = (RichTextBox)window.FindName("SelectionDetails");
                Assert.Contains("500", new TextRange(details.Document.ContentStart, details.Document.ContentEnd).Text);
                var outputDetail = Assert.Single(details.Document.Blocks.OfType<Paragraph>(), paragraph =>
                    paragraph.Inlines.FirstInline is Bold bold &&
                    new TextRange(bold.ContentStart, bold.ContentEnd).Text == "Output index:");
                Assert.Equal(" 0", Assert.IsType<Run>(outputDetail.Inlines.LastInline).Text);
                Assert.NotNull(((DataGrid)window.FindName("EventsGrid")).SelectedItem);
                var eventDetails = (RichTextBox)window.FindName("EventDetails");
                var generalDetails = (RichTextBox)window.FindName("GeneralDetails");
                var eventTabs = Assert.IsType<TabControl>(window.FindName("EventDetailsTabs"));
                Assert.Equal(new[] { "General", "Event" }, eventTabs.Items.Cast<TabItem>().Select(tab => tab.Header));
                Assert.Equal(1, eventTabs.SelectedIndex);
                string GeneralText() => new TextRange(generalDetails.Document.ContentStart, generalDetails.Document.ContentEnd).Text;
                string EventText() => new TextRange(eventDetails.Document.ContentStart, eventDetails.Document.ContentEnd).Text;
                Assert.Contains("SamplingStop", GeneralText());
                Assert.Contains("UTC timestamp:", GeneralText());
                Assert.Contains("Process ID:", GeneralText());
                Assert.Contains("Thread ID:", GeneralText());
                Assert.Contains("Related activity ID:", GeneralText());
                Assert.DoesNotContain("SelectedTokenId:", GeneralText());
                Assert.Contains("SelectedTokenId:", EventText());
                Assert.DoesNotContain("UTC timestamp:", EventText());
                Assert.DoesNotContain("Related activity ID:", EventText());
                eventTabs.SelectedIndex = 0;
                Pump();
                Assert.True(generalDetails.IsVisible);
                var generalParagraph = generalDetails.Document.Blocks.FirstBlock;
                typeof(MainWindow).GetMethod("RefreshViews", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!
                    .Invoke(window, null);
                Pump();
                Assert.Equal(0, eventTabs.SelectedIndex);
                Assert.Same(generalParagraph, generalDetails.Document.Blocks.FirstBlock);
                eventTabs.SelectedIndex = 1;
                Pump();
                Assert.True(eventDetails.IsVisible);
                var eventProperty = Assert.Single(eventDetails.Document.Blocks.OfType<Paragraph>(), paragraph =>
                    paragraph.Inlines.FirstInline is Bold bold &&
                    new TextRange(bold.ContentStart, bold.ContentEnd).Text == "SelectedTokenId:");
                Assert.Equal(" 500", Assert.IsType<Run>(eventProperty.Inlines.LastInline).Text);
                ((TabControl)window.FindName("DetailsTabs")).SelectedIndex = 1;
                ScrollViewer.SetHorizontalScrollBarVisibility(tokens, ScrollBarVisibility.Visible);
                Pump();
                var tokenItem = (ListBoxItem)tokens.ItemContainerGenerator.ContainerFromIndex(0);
                var tokenChrome = (Border)tokenItem.Template.FindName("Chrome", tokenItem);
                Assert.True(tokenChrome.ActualHeight >= 40, $"Token label is squeezed by the scrollbar: {tokenChrome.ActualHeight}");
                var tokenLabel = (ContentPresenter)tokenChrome.Child;
                Assert.InRange(Math.Abs(tokenLabel.ActualHeight - tokenLabel.DesiredSize.Height), 0, 1);
                var labelCenter = tokenLabel.TranslatePoint(new Point(0, tokenLabel.ActualHeight / 2), tokenChrome).Y;
                Assert.InRange(Math.Abs(labelCenter - tokenChrome.ActualHeight / 2), 0, 1);
                ScrollViewer.SetHorizontalScrollBarVisibility(tokens, ScrollBarVisibility.Auto);
                Pump();
                var prompt = (TextBox)window.FindName("PromptText");
                var inspector = (GroupBox)window.FindName("RequestInspectorPanel");
                var selection = (GroupBox)window.FindName("TokenSelectionPanel");
                var inspectorPosition = inspector.TranslatePoint(new Point(), window);
                var selectionPosition = selection.TranslatePoint(new Point(), window);
                Assert.InRange(Math.Abs(inspectorPosition.Y - selectionPosition.Y), 0, 1);
                Assert.True(inspectorPosition.X + inspector.ActualWidth <= selectionPosition.X);
                Assert.True(requests.TranslatePoint(new Point(0, requests.ActualHeight), window).Y <= inspectorPosition.Y);
                Assert.True(rows.ActualHeight >= 100, $"Candidate table is clipped: {rows.ActualHeight}");
                Assert.True(prompt.ActualHeight >= 60, $"Prompt view is clipped: {prompt.ActualHeight}");
                Assert.StartsWith("<|im_start|>user\n", prompt.Text);
                Assert.EndsWith("\\0Z", prompt.Text);
                Assert.True(((Button)window.FindName("CopyPromptButton")).IsEnabled);
                Assert.True(((MenuItem)window.FindName("CapturePrompt")).IsChecked);
                AssertContrast(window.Foreground, window.Background);
                AssertContrast(prompt.Foreground, prompt.Background);
                AssertContrast(rows.Foreground, rows.Background);
                var detailsBackground = ((Border)details.Parent).Background;
                AssertContrast(((Bold)outputDetail.Inlines.FirstInline).Foreground, detailsBackground);
                AssertContrast(((Run)outputDetail.Inlines.LastInline).Foreground, detailsBackground);
                var eventBackground = ((Border)eventDetails.Parent).Background;
                AssertContrast(((Bold)eventProperty.Inlines.FirstInline).Foreground, eventBackground);
                AssertContrast(((Run)eventProperty.Inlines.LastInline).Foreground, eventBackground);
                var live = (Button)window.FindName("LiveButton");
                AssertContrast(live.Foreground, live.Background);
                var liveContent = (StackPanel)live.Content;
                AssertContrast(((System.Windows.Shapes.Path)liveContent.Children[0]).Stroke, live.Background);
                AssertContrast(((TextBlock)liveContent.Children[1]).Foreground, live.Background);
                foreach (var panelName in new[] { "RequestsPanel", "RequestInspectorPanel", "TokenSelectionPanel" })
                {
                    var panel = (GroupBox)window.FindName(panelName);
                    var header = (StackPanel)panel.Header;
                    var icon = (System.Windows.Shapes.Path)header.Children[0];
                    var label = (TextBlock)header.Children[1];
                    Assert.True(label.FontSize >= 18, $"Section heading is too small: {label.FontSize}");
                    Assert.True(Math.Max(icon.ActualWidth, icon.ActualHeight) >= 20,
                        $"{panelName} icon is too small: {icon.ActualWidth} x {icon.ActualHeight}");
                    Assert.Null(icon.Fill);
                    var color = ((SolidColorBrush)icon.Stroke).Color;
                    Assert.False(color.R == color.G && color.G == color.B);
                    AssertContrast(icon.Stroke, ((Border)VisualTreeHelper.GetChild(panel, 0)).Background);
                }
                ((TabControl)window.FindName("DetailsTabs")).SelectedIndex = 0;
                Pump();
                CheckRecordNavigation(window, requests);
                var events = (DataGrid)window.FindName("EventsGrid");
                CheckRecordNavigation(window, events);
                var candidate = events.Items.Cast<TraceRecord>().First(record => record.Name == "TokenCandidate");
                events.SelectedIndex = events.Items.IndexOf(candidate) - 1;
                tokens.SelectedIndex = -1;
                PressKey(events, Key.Down);
                Assert.Same(candidate, events.SelectedItem);
                Assert.Same(candidate, events.CurrentCell.Item);
                Assert.Equal(0, tokens.SelectedIndex);
                Assert.Contains("TokenCandidate", GeneralText());
                Assert.Contains("RawLogit:", EventText());
                var width = window.Width;
                window.Width = window.MinWidth;
                Pump();
                CheckHorizontalScrolling(requests);
                CheckHorizontalScrolling(events);
                window.Width = width;
                Pump();
                var eventMenu = OpenEventMenu(window);
                SetEventChecked(eventMenu, "SamplingStop", false);
                var filteredEvents = (DataGrid)window.FindName("EventsGrid");
                Assert.DoesNotContain(filteredEvents.Items.Cast<TraceRecord>(), record => record.Name == "SamplingStop");
                tokens.SelectedIndex = -1;
                tokens.SelectedIndex = 0;
                Assert.DoesNotContain(filteredEvents.Items.Cast<TraceRecord>(), record => record.Name == "SamplingStop");
                Assert.True(eventMenu.IsOpen);
                eventMenu.IsOpen = false;
                requests.SelectedIndex = 1;
                requests.SelectedIndex = 0;
                Assert.DoesNotContain(filteredEvents.Items.Cast<TraceRecord>(), record => record.Name == "SamplingStop");
                var generationRecords = ((RequestTrace)requests.Items[0]).Events.ToArray();
                var fileInput = new TraceInput();
                typeof(MainWindow).GetMethod("Begin", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!
                    .Invoke(window, [fileInput]);
                fileInput.OpenFile(filePath);
                Assert.Null(window.FindName("WorkspaceTabs"));
                Assert.IsType<Grid>(window.FindName("InferenceWorkspace"));
                Assert.Null(window.FindName("FileIoGrid"));
                var timeline = (DataGrid)window.FindName("EventsGrid");
                var fileStore = (TraceStore)typeof(MainWindow)
                    .GetField("store", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!
                    .GetValue(window)!;
                deadline = DateTime.UtcNow.AddSeconds(15);
                while (fileStore.FileIo.Operations.Count < 10 && DateTime.UtcNow < deadline)
                {
                    Pump();
                    Thread.Sleep(20);
                }
                Assert.Equal(10, fileStore.FileIo.Operations.Count);
                Assert.Empty(timeline.Items.Cast<object>());
                Assert.Contains("Model tensor path not captured", ((TextBlock)window.FindName("FileIoStatus")).Text);
                foreach (var record in modelRecords) fileStore.Add(record);
                typeof(MainWindow).GetMethod("RefreshViews", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!
                    .Invoke(window, null);
                var diskEvents = timeline.Items.Cast<TraceRecord>().Where(record => record.IsFileIo).ToArray();
                Assert.Equal(2, diskEvents.Length);
                Assert.All(diskEvents, record =>
                    Assert.Equal(@"\Device\FixtureVolume\model.safetensors", record.Get("FileName")));
                Assert.Equal(modelRecords.Count + diskEvents.Length, timeline.Items.Count);
                Assert.Equal(timeline.Items.Cast<TraceRecord>().OrderBy(record => record.RelativeMs),
                    timeline.Items.Cast<TraceRecord>());
                ((TabControl)window.FindName("DetailsTabs")).SelectedIndex = 0;
                Pump();
                timeline.SelectedItem = diskEvents[0];
                var diskDetails = new TextRange(eventDetails.Document.ContentStart, eventDetails.Document.ContentEnd).Text;
                Assert.Contains(diskEvents[0].DisplayValue("IOSize"), diskDetails);
                Assert.Contains("ByteOffset", diskDetails);
                Assert.Contains("1311768467463790320", diskDetails);
                Assert.Contains(@"\Device\FixtureVolume\model.safetensors", diskDetails);
                Assert.False(((MenuItem)window.FindName("CaptureFileIo")).IsChecked);
                var unrelated = diskEvents[0] with
                {
                    Fields = new Dictionary<string, string> { ["FileName"] = @"C:\unrelated.log" }
                };
                for (int i = 0; i < 10000; i++) fileStore.Add(unrelated);
                fileStore.EndSource();
                typeof(MainWindow).GetMethod("RefreshViews", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!
                    .Invoke(window, null);
                Assert.Equal(2, timeline.Items.Cast<TraceRecord>().Count(record => record.IsFileIo));
                Assert.Same(diskEvents[0], timeline.SelectedItem);
                Assert.Single(requests.Items.Cast<object>());
                eventMenu = OpenEventMenu(window);
                Assert.All(EventItems(eventMenu),
                    item => Assert.True(item.IsChecked));
                ((MenuItem)eventMenu.Items[1]).RaiseEvent(new RoutedEventArgs(MenuItem.ClickEvent));
                Assert.Empty(timeline.Items.Cast<object>());
                Assert.Empty(new TextRange(eventDetails.Document.ContentStart, eventDetails.Document.ContentEnd).Text.Trim());
                Assert.Empty(GeneralText().Trim());
                eventMenu.IsOpen = false;
                foreach (var key in new[] { Key.Up, Key.Down, Key.Home, Key.End }) PressKey(timeline, key);
                Assert.Null(timeline.SelectedItem);
                eventMenu = OpenEventMenu(window);
                SetEventChecked(eventMenu, "FileRead", true);
                Assert.Equal(2, timeline.Items.Count);
                Assert.All(timeline.Items.Cast<TraceRecord>(), record => Assert.Equal("FileRead", record.Name));
                eventMenu.IsOpen = false;
                CheckRecordNavigation(window, timeline);
                eventMenu = OpenEventMenu(window);
                timeline.SelectedItem = diskEvents[0];
                SetEventChecked(eventMenu, "ModelLoadStart", true);
                Assert.Equal(3, timeline.Items.Count);
                Assert.Equal($"3 / {modelRecords.Count + diskEvents.Length}",
                    ((TextBlock)window.FindName("EventFilterCount")).Text);
                Assert.Same(diskEvents[0], timeline.SelectedItem);
                typeof(MainWindow).GetMethod("RefreshViews", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!
                    .Invoke(window, null);
                Assert.Equal(3, timeline.Items.Count);
                Assert.Same(diskEvents[0], timeline.SelectedItem);
                Assert.Equal(modelRecords.Count + diskEvents.Length,
                    fileStore.EventsFor((RequestTrace)requests.SelectedItem).Count());
                Assert.Equal(2, fileStore.FileIo.ModelOperations.Count);
                ((MenuItem)eventMenu.Items[0]).RaiseEvent(new RoutedEventArgs(MenuItem.ClickEvent));
                Assert.Equal(modelRecords.Count + diskEvents.Length, timeline.Items.Count);
                Assert.All(EventItems(eventMenu),
                    item => Assert.True(item.IsChecked));
                eventMenu.IsOpen = false;
                CheckHeadWindow(window, headPath, generationRecords);
                CheckCacheWindow(window, cacheRecords);
                CheckPrefixWindow(window, prefixRecords);
                CheckDecisionWindow(window, decisionRecords);
                CheckInspectorScroll(window);
                var cleared = CheckClearEvents(window);
                Pump();
                GC.Collect();
                GC.WaitForPendingFinalizers();
                GC.Collect();
                Assert.All(cleared, reference => Assert.False(reference.IsAlive));
                result.SetResult();
            }
            catch (Exception exception) { result.SetException(exception); }
            finally
            {
                window?.Close();
                Pump();
                Dispatcher.CurrentDispatcher.InvokeShutdown();
            }
        });
        thread.SetApartmentState(ApartmentState.STA);
        thread.Start();
        return result.Task.WaitAsync(TimeSpan.FromSeconds(30));
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static WeakReference[] CheckClearEvents(MainWindow window)
    {
        var binding = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic;
        using var input = new TraceInput();
        typeof(MainWindow).GetMethod("Begin", binding)!.Invoke(window, [input]);
        var store = (TraceStore)typeof(MainWindow).GetField("store", binding)!.GetValue(window)!;
        var completed = Guid.NewGuid();
        var active = Guid.NewGuid();
        void Add(string name, Guid activity, params (string Key, string Value)[] fields) =>
            store.Add(new(DateTime.UtcNow, 1, 1, 1, activity, Guid.Empty, name,
                fields.ToDictionary(field => field.Key, field => field.Value)));
        Add("HttpRequestStart", completed, ("Method", "POST"), ("Path", "/v1/chat/completions"));
        Add("SamplingStop", completed, ("OutputIndex", "0"), ("SelectedTokenId", "2"));
        Add("HttpRequestStop", completed, ("StatusCode", "200"));
        Add("HttpRequestStart", active, ("Method", "POST"));
        var activeRequest = store.Requests[1];
        WeakReference[] cleared =
        [
            new(store.Requests[0]), new(store.Requests[0].Tokens[0]), new(store.Requests[0].Events[1])
        ];
        var refresh = typeof(MainWindow).GetMethod("RefreshViews", binding)!;
        refresh.Invoke(window, null);
        var requests = (DataGrid)window.FindName("RequestsGrid");
        requests.SelectedIndex = 0;
        var events = (DataGrid)window.FindName("EventsGrid");
        events.SelectedIndex = 1;
        Assert.NotEmpty(((RichTextBox)window.FindName("EventDetails")).Document.Blocks);
        // Hidden output panes must not retain data from previously selected requests.
        ((DataGrid)window.FindName("HeadValuesGrid")).ItemsSource = new[] { new object() };
        ((ComboBox)window.FindName("DecisionQuestions")).ItemsSource = new[] { new object() };
        var button = (Button)window.FindName("ClearEventsButton");
        Assert.Equal("Clear events", button.Content);
        Assert.True(button.IsEnabled);
        button.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        Pump();
        Assert.Same(activeRequest, Assert.Single(requests.Items.Cast<RequestTrace>()));
        Assert.Same(activeRequest, requests.SelectedItem);
        Assert.Single(events.Items.Cast<TraceRecord>());
        Assert.Empty(((ListBox)window.FindName("TokensList")).Items);
        Assert.Empty(((DataGrid)window.FindName("CandidatesGrid")).Items);
        Assert.Empty(((DataGrid)window.FindName("HeadValuesGrid")).Items);
        Assert.Empty(((ComboBox)window.FindName("DecisionQuestions")).Items);
        Assert.Empty(((RichTextBox)window.FindName("EventDetails")).Document.Blocks);
        Assert.Null(typeof(MainWindow).GetField("displayedEvent", binding)!.GetValue(window));
        Assert.Contains("Retained: 1/200 requests, 1/50000 events", ((TextBlock)window.FindName("RetentionStatus")).Text);
        Add("HttpRequestStop", active);
        refresh.Invoke(window, null);
        button.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        Pump();
        Assert.Empty(requests.Items);
        Assert.Empty(events.Items);
        Assert.Empty(((TextBox)window.FindName("PromptText")).Text);
        Assert.Empty(((DataGrid)window.FindName("DecisionCandidatesGrid")).Items);
        Assert.Empty(((RichTextBox)window.FindName("HeadDetails")).Document.Blocks);
        Assert.Equal(0, store.EventCount);
        Assert.Same(input, typeof(MainWindow).GetField("input", binding)!.GetValue(window));
        Add("HttpRequestStart", Guid.NewGuid());
        refresh.Invoke(window, null);
        Assert.Single(requests.Items.Cast<RequestTrace>());
        return cleared;
    }

    private static void CheckTokenSamplingWindow(MainWindow window)
    {
        var binding = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic;
        using var input = new TraceInput();
        typeof(MainWindow).GetMethod("Begin", binding)!.Invoke(window, [input]);
        var store = (TraceStore)typeof(MainWindow).GetField("store", binding)!.GetValue(window)!;
        var activity = Guid.NewGuid();
        void Add(string name, params (string Key, string Value)[] fields) =>
            store.Add(new(DateTime.UtcNow, 1, Environment.ProcessId, 1, activity, Guid.Empty, name,
                fields.ToDictionary(field => field.Key, field => field.Value)));
        Add("HttpRequestStart", ("Method", "POST"), ("Path", "/v1/chat/completions"));
        Add("GenerationStart", ("Temperature", "0.5"));
        Add("SamplingStop", ("OutputIndex", "0"), ("SelectedTokenId", "2"), ("SamplerApplied", "True"),
            ("Success", "True"), ("RandomDraw", "True"), ("UniformDraw", "0.52659268191340969"));
        foreach (var (rank, probability) in new[] { (3, "0.125"), (1, "0.5"), (2, "0.25") })
            Add("TokenCandidate", ("OutputIndex", "0"), ("TokenId", $"{rank}"), ("Rank", $"{rank}"),
                ("SamplerApplied", "True"), ("SamplingProbability", probability), ("Selected", $"{rank == 2}"),
                ("RawLogit", "28.004036"), ("RawProbability", "0.031401560883714"));
        Add("TokenText", ("OutputIndex", "0"), ("TokenId", "2"), ("Bytes", "20776F726C64"), ("Selected", "True"));
        Add("SamplingStop", ("OutputIndex", "1"), ("SelectedTokenId", "1"), ("SamplerApplied", "True"),
            ("Success", "True"), ("RandomDraw", "False"), ("UniformDraw", "0"));
        Add("TokenCandidate", ("OutputIndex", "1"), ("TokenId", "1"), ("Rank", "1"),
            ("SamplerApplied", "True"), ("SamplingProbability", "1"), ("Selected", "True"));
        Add("TokenCandidate", ("OutputIndex", "1"), ("TokenId", "2"), ("Rank", "2"),
            ("SamplerApplied", "True"), ("SamplingProbability", "0"), ("Selected", "False"));
        typeof(MainWindow).GetMethod("RefreshViews", binding)!.Invoke(window, null);
        ((DataGrid)window.FindName("RequestsGrid")).SelectedIndex = 0;
        var tokens = (ListBox)window.FindName("TokensList");
        tokens.SelectedIndex = 0;
        Pump();
        var grid = (DataGrid)window.FindName("CandidatesGrid");
        Assert.Equal(2, grid.FrozenColumnCount);
        var beforeTemperature = Assert.Single(grid.Columns, column => Equals(column.Header, "Logit before temperature"));
        var afterTemperature = Assert.Single(grid.Columns, column => Equals(column.Header, "Logit after temperature"));
        Assert.Equal(beforeTemperature.DisplayIndex + 1, afterTemperature.DisplayIndex);
        var label = (TextBlock)window.FindName("RandomDrawLabel");
        Assert.Equal("Random draw (u): 0.52659", label.Text);
        Assert.True(label.IsVisible);
        Assert.True(label.FontSize >= 24);
        Assert.True(label.ActualHeight >= 48);
        var detailsBorder = (Border)((RichTextBox)window.FindName("SelectionDetails")).Parent;
        Assert.True(label.TranslatePoint(new Point(), window).Y >=
            detailsBorder.TranslatePoint(new Point(0, detailsBorder.ActualHeight), window).Y);
        var row = Assert.IsType<CandidateRow>(grid.Items[1]);
        Assert.Equal(0.5, row.RangeStart);
        Assert.Equal(0.75, row.RangeEnd);
        void CheckCells(CandidateRow candidate, params (string Header, string Text)[] expected)
        {
            foreach (var (header, text) in expected)
            {
                var column = Assert.Single(grid.Columns, column => Equals(column.Header, header));
                grid.ScrollIntoView(candidate, column);
                Pump();
                Assert.Equal(text, Assert.IsType<TextBlock>(column.GetCellContent(candidate)).Text);
            }
        }
        CheckCells(row, ("Sampling probability", "0.25"), ("CDF", "0.75"),
            ("Range start (inclusive)", "0.5"), ("Range end (exclusive)", "0.75"),
            ("Logit before temperature", "28.00403"), ("Logit after temperature", "56.00807"),
            ("Raw probability", "0.0314"), ("Text (UTF-8 preview)", " world"));
        var textColumn = Assert.Single(grid.Columns, column => Equals(column.Header, "Text (UTF-8 preview)"));
        Assert.True(textColumn.ActualWidth >= 120);
        Assert.True(textColumn.GetCellContent(row).ActualWidth > 0);
        tokens.SelectedIndex = 1;
        Assert.Equal("Random draw (u): not used.", label.Text);
        var greedy = Assert.IsType<CandidateRow>(grid.Items[0]);
        Assert.Equal(1, greedy.Cdf);
        CheckCells(greedy, ("Sampling probability", "1.0"), ("CDF", "1.0"),
            ("Range start (inclusive)", "0.0"), ("Range end (exclusive)", "1.0"));
        CheckCells(Assert.IsType<CandidateRow>(grid.Items[1]), ("Sampling probability", "0.0"),
            ("CDF", "1.0"), ("Range start (inclusive)", "1.0"), ("Range end (exclusive)", "1.0"));
        tokens.SelectedIndex = -1;
        Assert.Equal("Random draw (u): no token selected.", label.Text);
        Assert.Empty(grid.Items.Cast<object>());
        Add("ThinkingToken", ("OutputIndex", "2"), ("TokenId", "151667"), ("Kind", "start"),
            ("ReasoningTokens", "1"), ("Forced", "False"));
        Add("ThinkingToken", ("OutputIndex", "3"), ("TokenId", "151668"), ("Kind", "end"),
            ("ReasoningTokens", "2"), ("Forced", "True"));
        typeof(MainWindow).GetMethod("RefreshViews", binding)!.Invoke(window, null);
        foreach (var (index, marker) in new[] { (2, "<think>"), (3, "</think>") })
        {
            tokens.SelectedIndex = index;
            Pump();
            Assert.Contains(marker, Assert.IsType<TokenStep>(tokens.SelectedItem).Display);
            var details = (RichTextBox)window.FindName("SelectionDetails");
            var displayed = new TextRange(details.Document.ContentStart, details.Document.ContentEnd).Text;
            Assert.Contains(marker, displayed);
            Assert.Contains("THINKING", displayed);
        }
    }

    private static void CheckCaptureToolbar(MainWindow window)
    {
        Assert.Null(window.FindName("WorkspaceTabs"));
        var workspace = Assert.IsType<Grid>(window.FindName("InferenceWorkspace"));
        Assert.IsType<DockPanel>(workspace.Parent);
        var toolbar = Assert.IsType<StackPanel>(window.FindName("CaptureToolbar"));
        var logo = (Image)window.FindName("BrandLogo");
        var buttons = new[] { "OpenButton", "LiveButton", "StopButton", "ClearEventsButton", "CaptureOptionsButton", "HelpButton" }
            .Select(name => Assert.IsType<Button>(window.FindName(name))).ToArray();
        void CheckPlacement()
        {
            double right = logo.TranslatePoint(new Point(logo.ActualWidth, 0), window).X;
            double center = logo.TranslatePoint(new Point(0, logo.ActualHeight / 2), window).Y;
            foreach (var button in buttons)
            {
                Assert.Same(toolbar, button.Parent);
                var location = button.TranslatePoint(new Point(), window);
                Assert.True(location.X >= right, $"{button.Name} overlaps the logo or previous toolbar button.");
                Assert.InRange(Math.Abs(location.Y + button.ActualHeight / 2 - center), 0, 1);
                right = location.X + button.ActualWidth;
            }
            Assert.True(right <= window.ActualWidth);
            var requests = (GroupBox)window.FindName("RequestsPanel");
            Assert.True(requests.TranslatePoint(new Point(), window).Y >=
                logo.TranslatePoint(new Point(0, logo.ActualHeight), window).Y);
            var status = (TextBlock)window.FindName("CaptureStatus");
            Assert.True(status.TranslatePoint(new Point(), window).Y >
                requests.TranslatePoint(new Point(0, requests.ActualHeight), window).Y);
        }
        CheckPlacement();
        double width = window.Width;
        window.Width = window.MinWidth;
        Pump();
        CheckPlacement();
        window.Width = width;
        Pump();
        var captureOptions = (Button)window.FindName("CaptureOptionsButton");
        captureOptions.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        Pump();
        var menu = Assert.IsType<ContextMenu>(captureOptions.ContextMenu);
        Assert.True(menu.IsOpen);
        Assert.Same(captureOptions, menu.PlacementTarget);
        var options = menu.Items.OfType<MenuItem>().Where(item => item.IsCheckable).ToArray();
        Assert.Equal(5, options.Length);
        foreach (var option in options)
        {
            Assert.True(option.IsCheckable);
            Assert.True(option.StaysOpenOnClick);
            bool original = option.IsChecked;
            var peer = new System.Windows.Automation.Peers.MenuItemAutomationPeer(option);
            var toggle = Assert.IsAssignableFrom<System.Windows.Automation.Provider.IToggleProvider>(
                peer.GetPattern(System.Windows.Automation.Peers.PatternInterface.Toggle));
            toggle.Toggle();
            Pump();
            Assert.Equal(!original, option.IsChecked);
            Assert.True(menu.IsOpen);
            toggle.Toggle();
            Assert.Equal(original, option.IsChecked);
        }
        menu.IsOpen = false;
        captureOptions.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        Pump();
        Assert.True(menu.IsOpen);
        Assert.False(((MenuItem)window.FindName("RecordFile")).IsChecked);
        Assert.True(((MenuItem)window.FindName("CapturePrompt")).IsChecked);
        CheckCaptureBuffers(window);
        menu.IsOpen = false;
    }

    private static void CheckCaptureBuffers(MainWindow window)
    {
        var binding = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic;
        var bufferMenu = (MenuItem)window.FindName("CaptureBufferMenu");
        var presets = bufferMenu.Items.Cast<MenuItem>().ToArray();
        Assert.True(presets[1].IsChecked);
        foreach (var (index, mb, capacity) in new[] { (0, 64, 4096), (2, 256, 65536), (1, 128, 32768) })
        {
            var preset = presets[index];
            preset.IsChecked = !preset.IsChecked;
            preset.RaiseEvent(new RoutedEventArgs(MenuItem.ClickEvent));
            Assert.Same(preset, Assert.Single(presets, option => option.IsChecked));
            Assert.Equal(mb, typeof(MainWindow).GetField("captureBufferSizeMB", binding)!.GetValue(window));
            Assert.Equal(capacity, typeof(MainWindow).GetField("captureQueueCapacity", binding)!.GetValue(window));
            preset.IsChecked = false;
            preset.RaiseEvent(new RoutedEventArgs(MenuItem.ClickEvent));
            Assert.True(preset.IsChecked);
        }
    }

    private static void CheckGlobalEventFilter(MainWindow window)
    {
        var binding = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic;
        var menu = (ContextMenu)window.FindName("EventFilterMenu");
        var requests = (DataGrid)window.FindName("RequestsGrid");
        var events = (DataGrid)window.FindName("EventsGrid");
        void Rebuild() => typeof(MainWindow).GetMethod("EventFilterOpened", binding)!
            .Invoke(window, [menu, new RoutedEventArgs()]);
        Rebuild();
        Assert.Empty(requests.Items.Cast<object>());
        Assert.Equal(47, EventItems(menu).Count());
        Assert.Equal(8, menu.Items.OfType<MenuItem>().Count(item => item.Items.Count > 0));
        Assert.Contains(EventItems(menu), item => item.Tag as string == "TensorGpuAllocationFailed");
        Assert.Contains(EventItems(menu), item => item.Tag as string == "DecisionQuestionStop");
        Assert.Contains(EventItems(menu), item => item.Tag as string == "FileRead");

        var input = new TraceInput();
        typeof(MainWindow).GetMethod("Begin", binding)!.Invoke(window, [input]);
        Assert.False(((MenuItem)window.FindName("CaptureBufferMenu")).IsEnabled);
        var publish = typeof(TraceInput).GetMethod("Publish", binding)!;
        var first = Guid.NewGuid();
        var second = Guid.NewGuid();
        foreach (var (activity, name) in new[]
        {
            (first, "HttpRequestStart"), (second, "HttpRequestStart"), (second, "FutureDiagnostic")
        })
            publish.Invoke(input, [new TraceRecord(DateTime.UtcNow, 0, 1, 1, activity, Guid.Empty,
                name, new Dictionary<string, string>()), false]);
        typeof(MainWindow).GetMethod("Drain", binding)!.Invoke(window, null);
        Assert.True(((MenuItem)window.FindName("CaptureBufferMenu")).IsEnabled);
        requests.SelectedIndex = 0;
        var idColumn = Assert.IsType<DataGridTextColumn>(window.FindName("EventIdColumn"));
        Assert.Equal("Event ID", idColumn.Header);
        object EventId(TraceRecord record) => ((System.Windows.Data.Binding)idColumn.Binding).Converter
            .Convert(record, typeof(int), null!, System.Globalization.CultureInfo.InvariantCulture);
        Assert.Equal(1, EventId(Assert.Single(events.Items.Cast<TraceRecord>())));
        Rebuild();
        var other = Assert.Single(menu.Items.OfType<MenuItem>(), item => item.Header as string == "Other");
        Assert.Equal("FutureDiagnostic", Assert.Single(other.Items.Cast<MenuItem>()).Tag);
        Assert.DoesNotContain(events.Items.Cast<TraceRecord>(), record => record.Name == "FutureDiagnostic");
        SetEventChecked(menu, "FutureDiagnostic", false);
        requests.SelectedIndex = 1;
        Assert.Single(events.Items.Cast<TraceRecord>());
        Assert.Equal(1, EventId(Assert.Single(events.Items.Cast<TraceRecord>())));
        Rebuild();
        Assert.False(Assert.Single(EventItems(menu), item => item.Tag as string == "FutureDiagnostic").IsChecked);
        ((MenuItem)menu.Items[1]).RaiseEvent(new RoutedEventArgs(MenuItem.ClickEvent));
        Assert.All(EventItems(menu), item => Assert.False(item.IsChecked));
        Assert.Empty(events.Items.Cast<TraceRecord>());
        ((MenuItem)menu.Items[0]).RaiseEvent(new RoutedEventArgs(MenuItem.ClickEvent));
        Assert.All(EventItems(menu), item => Assert.True(item.IsChecked));
        Assert.Equal(2, events.Items.Count);
        Assert.Equal(new object[] { 1, 2 }, events.Items.Cast<TraceRecord>().Select(EventId));
        SetEventChecked(menu, "HttpRequestStart", false);
        Assert.Equal(2, EventId(Assert.Single(events.Items.Cast<TraceRecord>())));
        typeof(MainWindow).GetMethod("Begin", binding)!.Invoke(window, [new TraceInput()]);
        typeof(MainWindow).GetMethod("Drain", binding)!.Invoke(window, null);
        Rebuild();
        Assert.Equal(47, EventItems(menu).Count());
        Assert.All(EventItems(menu), item => Assert.True(item.IsChecked));
    }

    private static void CheckInspectorScroll(MainWindow window)
    {
        var binding = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic;
        using var input = new TraceInput();
        typeof(MainWindow).GetMethod("Begin", binding)!.Invoke(window, [input]);
        var store = (TraceStore)typeof(MainWindow).GetField("store", binding)!.GetValue(window)!;
        var activity = Guid.NewGuid();
        var timestamp = DateTime.UtcNow;
        store.Add(new(timestamp, 0, 1, 1, activity, Guid.Empty, "HttpRequestStart",
            new Dictionary<string, string> { ["Method"] = "POST", ["Path"] = "/v1/chat/completions" }));
        for (int index = 0; index < 200; index++)
            store.Add(new(timestamp.AddMilliseconds(index + 1), index + 1, 1, 1, activity, Guid.Empty,
                "InspectorScrollFixture", new Dictionary<string, string>
                {
                    ["Index"] = $"{index}", ["Text"] = new string('A', 600)
                }));
        var refresh = typeof(MainWindow).GetMethod("RefreshViews", binding)!;
        refresh.Invoke(window, null);
        ((DataGrid)window.FindName("RequestsGrid")).SelectedIndex = 0;
        Pump();
        var events = (DataGrid)window.FindName("EventsGrid");
        events.SelectedIndex = 0;
        events.CurrentCell = new DataGridCellInfo(events.SelectedItem, events.Columns[0]);
        events.ScrollIntoView(events.SelectedItem, events.Columns[0]);
        Pump();
        Assert.IsType<DataGridCell>(events.Columns[0].GetCellContent(events.SelectedItem).Parent).Focus();
        Assert.True(events.IsKeyboardFocusWithin);
        var scroll = Assert.IsType<ScrollViewer>(events.Template.FindName("DG_ScrollViewer", events));
        scroll.ScrollToVerticalOffset(60);
        scroll.ScrollToHorizontalOffset(100);
        Pump();
        double vertical = scroll.VerticalOffset, horizontal = scroll.HorizontalOffset;
        Assert.True(vertical > 0, "The event list must be scrolled before refresh.");
        Assert.True(horizontal > 0, "The event list must be horizontally scrolled before refresh.");
        var selected = events.SelectedItem;
        refresh.Invoke(window, null);
        Pump();
        Assert.Same(selected, events.SelectedItem);
        Assert.Equal(vertical, scroll.VerticalOffset, 2);
        Assert.Equal(horizontal, scroll.HorizontalOffset, 2);
        store.Add(new(timestamp.AddMilliseconds(201), 201, 1, 1, activity, Guid.Empty,
            "InspectorScrollFixture", new Dictionary<string, string> { ["Index"] = "200" }));
        refresh.Invoke(window, null);
        Pump();
        Assert.Same(selected, events.SelectedItem);
        Assert.Equal(vertical, scroll.VerticalOffset, 2);
        Assert.Equal(horizontal, scroll.HorizontalOffset, 2);
    }

    private static void CheckDecisionWindow(MainWindow window, IReadOnlyList<TraceRecord> records)
    {
        var binding = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic;
        using var input = new TraceInput();
        typeof(MainWindow).GetMethod("Begin", binding)!.Invoke(window, [input]);
        var store = (TraceStore)typeof(MainWindow).GetField("store", binding)!.GetValue(window)!;
        foreach (var record in records.Where(record => record.Name != "DecisionCandidate")) store.Add(record);
        typeof(MainWindow).GetMethod("RefreshViews", binding)!.Invoke(window, null);
        var requests = (DataGrid)window.FindName("RequestsGrid");
        requests.SelectedIndex = 0;
        Pump();
        Assert.Equal(Visibility.Visible, ((DockPanel)window.FindName("DecisionOutputPanel")).Visibility);
        Assert.Equal(Visibility.Collapsed, ((DockPanel)window.FindName("TokenOutputPanel")).Visibility);
        Assert.Equal(Visibility.Collapsed, ((Grid)window.FindName("HeadOutputPanel")).Visibility);
        Assert.Equal("03   DECISIONS", ((TextBlock)window.FindName("OutputHeading")).Text);
        Assert.Equal("input\\0", ((TextBox)window.FindName("PromptText")).Text);
        var questions = (ComboBox)window.FindName("DecisionQuestions");
        Assert.Equal(4, questions.Items.Count);
        questions.SelectedIndex = 1;
        var selected = questions.SelectedItem;
        var candidates = (DataGrid)window.FindName("DecisionCandidatesGrid");
        Assert.Empty(candidates.Items.Cast<object>());
        foreach (var record in records.Where(record => record.Name == "DecisionCandidate")) store.Add(record);
        typeof(MainWindow).GetMethod("RefreshViews", binding)!.Invoke(window, null);
        Assert.Same(selected, questions.SelectedItem);
        Assert.Equal(2, candidates.Items.Count);
        const string expectedDetails = "Question object\n{\"name\":\"sensitive\"}\n\nRendered prompt sent to the model\nprompt";
        Assert.Equal(expectedDetails, ((TextBox)window.FindName("DecisionDetails")).Text);
        CheckRecordNavigation(window, candidates);
        CheckHorizontalScrolling(candidates);
        var events = (DataGrid)window.FindName("EventsGrid");
        events.SelectedItem = events.Items.Cast<TraceRecord>().First(record =>
            record.Name == "KvCacheUsed" && record.Integer("DecisionQuestionIndex") == 1);
        var details = (RichTextBox)window.FindName("EventDetails");
        Assert.Contains("BZ", new TextRange(details.Document.ContentStart, details.Document.ContentEnd).Text);
        Assert.Empty(((ListBox)window.FindName("TokensList")).Items.Cast<object>());
        questions.SelectedIndex = 3;
        Assert.Equal(expectedDetails, ((TextBox)window.FindName("DecisionDetails")).Text);
        Assert.Empty(candidates.Items.Cast<object>());
        requests.SelectedIndex = 1;
        Assert.Empty(questions.Items.Cast<object>());
    }

    private static void CheckCacheWindow(MainWindow window, IReadOnlyList<TraceRecord> records)
    {
        var binding = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic;
        using var input = new TraceInput();
        typeof(MainWindow).GetMethod("Begin", binding)!.Invoke(window, [input]);
        var store = (TraceStore)typeof(MainWindow).GetField("store", binding)!.GetValue(window)!;
        static bool Text(TraceRecord record) => record.Name is "KvCachePromptTokenText" or "KvCacheGeneratedTokenText";
        foreach (var record in records.Where(record => !Text(record))) store.Add(record);
        typeof(MainWindow).GetMethod("RefreshViews", binding)!.Invoke(window, null);
        var requests = (DataGrid)window.FindName("RequestsGrid");
        requests.SelectedIndex = 0;
        var events = (DataGrid)window.FindName("EventsGrid");
        var tokens = (ListBox)window.FindName("TokensList");
        int tokenCount = tokens.Items.Count;
        tokens.SelectedIndex = tokenCount - 1;
        var selectedToken = tokens.SelectedItem;
        var selected = events.Items.Cast<TraceRecord>().Last(record => record.Name == "KvCacheUsed");
        events.SelectedItem = selected;
        var details = (RichTextBox)window.FindName("EventDetails");
        string Details() => new TextRange(details.Document.ContentStart, details.Document.ContentEnd).Text;
        Assert.Contains("Incomplete text", Details());
        Assert.Contains("PROMPT / INPUT TEXT READ", Details());
        details.Focus();
        Assert.True(details.IsKeyboardFocusWithin);
        details.ScrollToVerticalOffset(120);
        Pump();
        double detailOffset = details.VerticalOffset;
        Assert.True(detailOffset > 0, "The cache event details must be scrolled before late mappings arrive.");
        foreach (var record in records.Where(Text)) store.Add(record);
        typeof(MainWindow).GetMethod("RefreshViews", binding)!.Invoke(window, null);
        Pump();
        Assert.Same(selected, events.SelectedItem);
        Assert.Equal(detailOffset, details.VerticalOffset, 2);
        Assert.Contains("A\U0001F30D\\0B\u00E9", Details());
        Assert.Contains("CD", Details());
        Assert.Contains("[0, 5); 4 prompt/input tokens reused", Details());
        Assert.DoesNotContain("Incomplete text", Details());
        Assert.Equal(tokenCount, tokens.Items.Count);
        Assert.Same(selectedToken, tokens.SelectedItem);
        var menu = OpenEventMenu(window);
        SetEventChecked(menu, "KvCacheUsed", false);
        Assert.DoesNotContain(events.Items.Cast<TraceRecord>(), record => record.Name == "KvCacheUsed");
        menu.IsOpen = false;
        events.SelectedItem = events.Items.Cast<TraceRecord>().First(record => record.Name == "KvCacheEntryAdded");
        Assert.Contains("ADDED CACHE ENTRY", Details());
        Assert.Contains("NFC", Details());
    }

    private static void CheckPrefixWindow(MainWindow window, IReadOnlyList<TraceRecord> records)
    {
        var binding = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic;
        using var input = new TraceInput();
        typeof(MainWindow).GetMethod("Begin", binding)!.Invoke(window, [input]);
        var store = (TraceStore)typeof(MainWindow).GetField("store", binding)!.GetValue(window)!;
        foreach (var record in records.Where(record => record.Name != "KvCachePromptTokenText")) store.Add(record);
        typeof(MainWindow).GetMethod("RefreshViews", binding)!.Invoke(window, null);
        ((DataGrid)window.FindName("RequestsGrid")).SelectedIndex = 0;
        var events = (DataGrid)window.FindName("EventsGrid");
        var prefix = events.Items.Cast<TraceRecord>().Single(record => record.Name == "KvCachePrefixReuse");
        events.SelectedItem = prefix;
        var details = (RichTextBox)window.FindName("EventDetails");
        string Details() => new TextRange(details.Document.ContentStart, details.Document.ContentEnd).Text;
        Assert.Contains("4/4 tokens reused", Details());
        Assert.Contains("no prompt backbone execution", Details());
        Assert.Contains("Incomplete text", Details());
        foreach (var record in records.Where(record => record.Name == "KvCachePromptTokenText")) store.Add(record);
        typeof(MainWindow).GetMethod("RefreshViews", binding)!.Invoke(window, null);
        Assert.Same(prefix, events.SelectedItem);
        Assert.Contains("ABCD", Details());
        Assert.DoesNotContain("Incomplete text", Details());
        Assert.Empty(((ListBox)window.FindName("TokensList")).Items.Cast<object>());
        var menu = OpenEventMenu(window);
        SetEventChecked(menu, "KvCachePrefixReuse", false);
        Assert.DoesNotContain(events.Items.Cast<TraceRecord>(), record => record.Name == "KvCachePrefixReuse");
        menu.IsOpen = false;
    }

    private static void CheckHeadWindow(MainWindow window, string path, IReadOnlyList<TraceRecord> generationRecords)
    {
        var binding = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic;
        var input = new TraceInput();
        typeof(MainWindow).GetMethod("Begin", binding)!.Invoke(window, [input]);
        input.OpenFile(path);
        var requests = (DataGrid)window.FindName("RequestsGrid");
        var deadline = DateTime.UtcNow.AddSeconds(15);
        while (requests.Items.Count < 4 && DateTime.UtcNow < deadline)
        {
            Pump();
            Thread.Sleep(20);
        }
        Assert.Equal(4, requests.Items.Count);
        requests.SelectedIndex = 0;
        Pump();
        var vector = (DataGrid)window.FindName("HeadValuesGrid");
        var headPanel = (Grid)window.FindName("HeadOutputPanel");
        var tokenPanel = (DockPanel)window.FindName("TokenOutputPanel");
        var heading = (TextBlock)window.FindName("OutputHeading");
        var details = (RichTextBox)window.FindName("HeadDetails");
        string Details() => new TextRange(details.Document.ContentStart, details.Document.ContentEnd).Text;
        Assert.Equal(Visibility.Visible, headPanel.Visibility);
        Assert.Equal(Visibility.Collapsed, tokenPanel.Visibility);
        Assert.Contains("EMBEDDING", heading.Text);
        Assert.Equal(1024, vector.Items.Count);
        Assert.Equal(-0.5, Assert.IsType<HeadValueRow>(vector.Items[0]).Value);
        Assert.True(vector.ActualHeight > 100 && vector.ActualWidth > 100);
        Assert.Contains("1024/1024", ((TextBlock)window.FindName("HeadOutputStatus")).Text);
        Assert.Equal("Input text", ((TabItem)window.FindName("PromptTab")).Header);
        Assert.Equal(new string('A', 4095) + "\U0001F30D\\0Z", ((TextBox)window.FindName("PromptText")).Text);
        Assert.Equal("Copy input", ((Button)window.FindName("CopyPromptButton")).Content);
        Assert.Contains("not used (no sampler)", Details());
        CheckRecordNavigation(window, vector);
        var menu = OpenEventMenu(window);
        SetEventChecked(menu, "TextHeadOutputChunk", false);
        Assert.DoesNotContain(((DataGrid)window.FindName("EventsGrid")).Items.Cast<TraceRecord>(),
            record => record.Name == "TextHeadOutputChunk");
        Assert.Equal(1024, vector.Items.Count);
        menu.IsOpen = false;
        requests.SelectedIndex = 1;
        Pump();
        Assert.Contains("SCALAR", heading.Text);
        Assert.Equal("-0.75", ((TextBox)window.FindName("HeadScalarText")).Text);
        Assert.Equal(Visibility.Collapsed, ((DockPanel)window.FindName("HeadValuesPanel")).Visibility);
        Assert.Equal(3, Grid.GetColumnSpan((Border)window.FindName("HeadDetailsBorder")));
        Assert.Contains("InitializationSeed: 42", Details());
        Assert.Contains("not a reward model or probability", Details());
        Assert.Empty(((ListBox)window.FindName("TokensList")).Items.Cast<object>());
        requests.SelectedIndex = 2;
        Assert.Empty(vector.Items.Cast<object>());
        Assert.Contains("fixture prefill failure", Details());
        requests.SelectedIndex = 3;
        Assert.Contains("not captured / unavailable", ((TextBox)window.FindName("HeadScalarText")).Text);
        Assert.Contains("fixture application failure", Details());
        var store = (TraceStore)typeof(MainWindow).GetField("store", binding)!.GetValue(window)!;
        foreach (var record in generationRecords) store.Add(record);
        typeof(MainWindow).GetMethod("RefreshViews", binding)!.Invoke(window, null);
        requests.SelectedItem = requests.Items.Cast<RequestTrace>().Single(request => request.GenerationStart is not null);
        Assert.Equal(Visibility.Collapsed, headPanel.Visibility);
        Assert.Equal(Visibility.Visible, tokenPanel.Visibility);
        Assert.Contains("TOKEN SELECTION", heading.Text);
        Assert.Equal("Rendered prompt", ((TabItem)window.FindName("PromptTab")).Header);
        Assert.Equal("Copy prompt", ((Button)window.FindName("CopyPromptButton")).Content);
        Assert.Equal(20, ((DataGrid)window.FindName("CandidatesGrid")).Items.Count);
    }

    private static void CheckRecordNavigation(MainWindow window, DataGrid grid)
    {
        Assert.True(grid.Items.Count >= 2);
        grid.SelectedIndex = 0;
        grid.CurrentCell = new DataGridCellInfo(grid.SelectedItem, grid.Columns[0]);
        grid.ScrollIntoView(grid.SelectedItem, grid.Columns[0]);
        Pump();
        Assert.IsType<DataGridCell>(grid.Columns[0].GetCellContent(grid.SelectedItem).Parent).Focus();
        foreach (var (key, index) in new[]
        {
            (Key.End, grid.Items.Count - 1), (Key.Down, grid.Items.Count - 1),
            (Key.Home, 0), (Key.Up, 0), (Key.Down, 1), (Key.Up, 0)
        })
        {
            var modifiers = Keyboard.Modifiers;
            PressKey(grid, key);
            Assert.True(index == grid.SelectedIndex,
                $"{grid.Name}: {key} expected row {index}, got {grid.SelectedIndex}; " +
                $"modifiers before={modifiers}, after={Keyboard.Modifiers}, focus={Keyboard.FocusedElement}");
            Assert.Same(grid.SelectedItem, grid.CurrentCell.Item);
        }
        var selected = grid.SelectedItem;
        PressKey(grid, Key.Right);
        Assert.Same(selected, grid.SelectedItem);
        Assert.Same(grid.Columns[1], grid.CurrentColumn);
        typeof(MainWindow).GetMethod("RefreshViews",
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!.Invoke(window, null);
        Pump();
        Assert.Same(selected, grid.SelectedItem);
        Assert.Same(grid.Columns[1], grid.CurrentColumn);
        Assert.True(grid.IsKeyboardFocusWithin);
        PressKey(grid, Key.Down);
        Assert.Equal(1, grid.SelectedIndex);
        Assert.Same(grid.Columns[1], grid.CurrentColumn);
        PressKey(grid, Key.Left);
        Assert.Same(grid.Columns[0], grid.CurrentColumn);
        PressKey(grid, Key.Home);
        grid.SelectedIndex = -1;
        PressKey(grid, Key.Down);
        Assert.Equal(0, grid.SelectedIndex);
    }

    private static void PressKey(DataGrid grid, Key key)
    {
        var target = grid.IsKeyboardFocusWithin && Keyboard.FocusedElement is UIElement focused ? focused : (UIElement)grid;
        var args = new KeyEventArgs(Keyboard.PrimaryDevice, PresentationSource.FromVisual(grid), Environment.TickCount, key)
        {
            RoutedEvent = Keyboard.PreviewKeyDownEvent
        };
        target.RaiseEvent(args);
        if (!args.Handled)
        {
            args.RoutedEvent = Keyboard.KeyDownEvent;
            target.RaiseEvent(args);
        }
        Pump();
    }

    private static void CheckHorizontalScrolling(DataGrid grid)
    {
        var scroll = Assert.IsType<ScrollViewer>(grid.Template.FindName("DG_ScrollViewer", grid));
        var bar = Assert.IsType<ScrollBar>(scroll.Template.FindName("PART_HorizontalScrollBar", scroll));
        Assert.Equal(Visibility.Visible, bar.Visibility);
        Assert.True(scroll.ScrollableWidth > 0,
            $"{grid.Name}: width={grid.ActualWidth}, viewport={scroll.ViewportWidth}, extent={scroll.ExtentWidth}, " +
            $"window={Window.GetWindow(grid).ActualWidth}, columns={string.Join(", ", grid.Columns.Select(column => column.ActualWidth))}");
        scroll.ScrollToRightEnd();
        Pump();
        Assert.True(scroll.HorizontalOffset > 0);
        scroll.ScrollToLeftEnd();
        Pump();
        Assert.Equal(0, scroll.HorizontalOffset);
    }

    private static ContextMenu OpenEventMenu(MainWindow window)
    {
        ((TabControl)window.FindName("DetailsTabs")).SelectedIndex = 0;
        Pump();
        var button = (Button)window.FindName("EventFilterButton");
        button.RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        Pump();
        Assert.True(button.ContextMenu.IsOpen);
        return button.ContextMenu;
    }

    private static void SetEventChecked(ContextMenu menu, string name, bool enabled)
    {
        var item = Assert.Single(EventItems(menu), item => item.Tag as string == name);
        Assert.True(item.IsCheckable);
        Assert.True(item.StaysOpenOnClick);
        item.IsChecked = enabled;
        item.RaiseEvent(new RoutedEventArgs(MenuItem.ClickEvent));
    }

    private static IEnumerable<MenuItem> EventItems(ContextMenu menu) =>
        menu.Items.OfType<MenuItem>().SelectMany(group => group.Items.OfType<MenuItem>());

    private static void Pump()
    {
        var frame = new DispatcherFrame();
        Dispatcher.CurrentDispatcher.BeginInvoke(DispatcherPriority.Background, () => frame.Continue = false);
        Dispatcher.PushFrame(frame);
    }

    private static void AssertContrast(Brush foreground, Brush background)
    {
        static double Luminance(Brush brush)
        {
            var color = ((SolidColorBrush)brush).Color;
            static double Linear(byte value) => value / 255.0 <= 0.04045
                ? value / 255.0 / 12.92 : Math.Pow((value / 255.0 + 0.055) / 1.055, 2.4);
            return 0.2126 * Linear(color.R) + 0.7152 * Linear(color.G) + 0.0722 * Linear(color.B);
        }
        var a = Luminance(foreground);
        var b = Luminance(background);
        Assert.True((Math.Max(a, b) + 0.05) / (Math.Min(a, b) + 0.05) >= 4.5);
    }

    private static async Task<string> Run(string executable, string arguments, string directory)
    {
        using var process = Process.Start(new ProcessStartInfo(executable, arguments) {
            WorkingDirectory = directory, UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true
        })!;
        var output = process.StandardOutput.ReadToEndAsync();
        var errors = process.StandardError.ReadToEndAsync();
        await process.WaitForExitAsync();
        var text = await output + await errors;
        Assert.True(process.ExitCode == 0, text);
        return text;
    }
}
