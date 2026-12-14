using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Data;
using System.Windows.Documents;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Threading;
using Microsoft.Win32;

namespace TokenTrail.ModelMonitor;

public partial class MainWindow : Window
{
    private TraceStore store = new();
    private TraceInput? input;
    private readonly DispatcherTimer timer = new() { Interval = TimeSpan.FromMilliseconds(250) };
    private bool refreshing;
    private bool ended;
    private bool closing;
    private string? displayedTokenDetails;
    private string? displayedHeadDetails;
    private TraceRecord? displayedEvent;
    private int displayedCacheRevision = -1;
    private readonly SortedSet<string> eventNames = new(TraceEventCatalog.Groups.Values.SelectMany(names => names), StringComparer.Ordinal);
    private HashSet<string>? includedEventNames;
    private TraceRecord[] timelineEvents = [];
    private int captureBufferSizeMB = 128;
    private int captureQueueCapacity = 32768;

    public MainWindow()
    {
        InitializeComponent();
        SourceInitialized += (_, _) => UpdateTitleBar();
        timer.Tick += (_, _) => Drain();
        Closing += CloseMonitor;
        timer.Start();
    }

    private void ShowHelp(object sender, RoutedEventArgs e)
    {
        try
        {
            Process.Start(new ProcessStartInfo(PrepareHelpPage()) { UseShellExecute = true });
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or Win32Exception)
        {
            CaptureStatus.Text = $"Cannot open ETW help: {error.Message}";
        }
    }

    private static string PrepareHelpPage()
    {
        using var stream = Application.GetResourceStream(
            new Uri("pack://application:,,,/TokenTrail.ModelMonitor;component/Help/etw.html")).Stream;
        using var content = new MemoryStream();
        stream.CopyTo(content);
        var bytes = content.ToArray();
        var directory = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "TokenTrail", "ModelMonitor", "Help");
        Directory.CreateDirectory(directory);
        var path = Path.Combine(directory, $"etw-{Convert.ToHexString(SHA256.HashData(bytes))}.html");
        File.WriteAllBytes(path, bytes);
        return path;
    }

    private void Begin(TraceInput next)
    {
        input?.Dispose();
        input = next;
        store = new();
        EventFilterMenu.IsOpen = false;
        CaptureOptionsMenu.IsOpen = false;
        eventNames.Clear();
        eventNames.UnionWith(TraceEventCatalog.Groups.Values.SelectMany(names => names));
        includedEventNames = null;
        timelineEvents = [];
        ended = false;
        OpenButton.IsEnabled = LiveButton.IsEnabled = false;
        RecordFile.IsEnabled = Detailed.IsEnabled = TokenText.IsEnabled = CapturePrompt.IsEnabled = CaptureFileIo.IsEnabled = false;
        CaptureBufferMenu.IsEnabled = false;
        StopButton.IsEnabled = true;
        ClearEventDetails();
        RefreshViews();
    }

    private void OpenFile(object sender, RoutedEventArgs e)
    {
        var dialog = new OpenFileDialog { Filter = "ETW trace (*.etl)|*.etl", CheckFileExists = true };
        if (dialog.ShowDialog(this) != true) return;
        var next = new TraceInput();
        Begin(next);
        next.OpenFile(dialog.FileName);
    }

    private void StartLive(object sender, RoutedEventArgs e)
    {
        string? path = null;
        if (RecordFile.IsChecked == true)
        {
            var dialog = new SaveFileDialog { Filter = "ETW trace (*.etl)|*.etl", DefaultExt = ".etl",
                FileName = $"token-trail-{DateTime.Now:yyyyMMdd-HHmmss}.etl", OverwritePrompt = true };
            if (dialog.ShowDialog(this) != true) return;
            path = dialog.FileName;
        }
        var next = new TraceInput(bufferSizeMB: captureBufferSizeMB, queueCapacity: captureQueueCapacity);
        var details = Detailed.IsChecked == true;
        var text = TokenText.IsChecked == true;
        var prompt = CapturePrompt.IsChecked == true;
        var fileIo = CaptureFileIo.IsChecked == true;
        Begin(next);
        next.StartLive(details, text, path, prompt, fileIo);
    }

    private async void StopCapture(object sender, RoutedEventArgs e)
    {
        var current = input;
        if (current is null) return;
        StopButton.IsEnabled = false;
        await Task.Run(current.Stop);
        await current.Completion;
        if (ReferenceEquals(input, current)) Drain();
    }

    private void Drain()
    {
        if (input is null) return;
        int count = 0;
        bool showPermissionError = false;
        while (count < 2000 && input.Records.TryRead(out var record))
        {
            eventNames.Add(record.Name);
            store.Add(record);
            count++;
        }
        input.PollLoss();
        CaptureStatus.Text = input.State;
        UpdateRetentionStatus();
        if (input.Completion.IsCompleted && !input.Records.TryPeek(out _))
        {
            if (!ended)
            {
                store.EndSource();
                ended = true;
                showPermissionError = input.LiveCapturePermissionDenied;
                count++;
            }
            OpenButton.IsEnabled = LiveButton.IsEnabled = true;
            RecordFile.IsEnabled = Detailed.IsEnabled = TokenText.IsEnabled = CapturePrompt.IsEnabled = CaptureFileIo.IsEnabled = true;
            CaptureBufferMenu.IsEnabled = true;
            StopButton.IsEnabled = false;
        }
        if (count > 0) RefreshViews();
        if (showPermissionError)
        {
            MessageBox.Show(this,
                "Windows denied permission to start live capture.\n\n" +
                "Model Monitor uses Event Tracing for Windows (ETW) to capture inference events and optional " +
                "Windows File I/O information. You need administrator privileges to capture this information.\n\n" +
                "Close Model Monitor, right-click TokenTrail.ModelMonitor.exe, choose \"Run as administrator\", " +
                "then click \"Start live\" again.\n\n" +
                "You can still open saved .etl files without administrator privileges.",
                "Live capture - administrator privileges required", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void ClearEvents(object sender, RoutedEventArgs e)
    {
        store.ClearCompleted();
        EventFilterMenu.IsOpen = false;
        while (EventFilterMenu.Items.Count > 3) EventFilterMenu.Items.RemoveAt(3);
        eventNames.Clear();
        eventNames.UnionWith(TraceEventCatalog.Groups.Values.SelectMany(names => names));
        eventNames.UnionWith(store.Rows.SelectMany(store.EventsFor).Select(record => record.Name));
        RefreshViews();
        UpdateRetentionStatus();
    }

    private void UpdateRetentionStatus()
    {
        RetentionStatus.Text = $"Retained: {store.Requests.Count}/200 requests, {store.EventCount}/50000 events " +
            $"(10000 per request). Retained LOAD summaries: {store.Rows.Count(row => row.Loading)}. " +
            $"Evicted detail rows: {store.EvictedRequests}; omitted details: {store.DiscardedDetails}. " +
            $"File I/O: {store.FileIo.ModelOperations.Count} model operations kept; " +
            $"recent buffer: {store.FileIo.Operations.Count}/10000; buffer evictions: {store.FileIo.Evicted}. " +
            $"ETW lost events: {input?.LostEvents ?? 0}; live UI queue drops: {input?.DroppedEvents ?? 0}. " +
            $"Input queue: {input?.Records.Count ?? 0:N0}/{input?.QueueCapacity ?? captureQueueCapacity:N0}; " +
            $"ETW buffer pool: {input?.BufferSizeMB ?? captureBufferSizeMB} MiB per live/recording session. " +
            "Missing starts/stops or candidates mean incomplete data, not zero values.";
    }

    private void RefreshViews()
    {
        var selected = RequestsGrid.SelectedItem as RequestTrace;
        var column = RequestsGrid.CurrentColumn;
        bool focused = RequestsGrid.IsKeyboardFocusWithin;
        refreshing = true;
        var rows = store.Rows.ToArray();
        // Explicit views avoid WPF's default-view cache retaining old, non-notifying snapshots.
        RequestsGrid.ItemsSource = new ListCollectionView(rows);
        RequestsGrid.SelectedItem = selected is not null && rows.Contains(selected)
            ? selected : rows.LastOrDefault();
        RestoreGridPosition(RequestsGrid, column, focused);
        refreshing = false;
        ShowRequest();
    }

    private void RequestSelected(object sender, SelectionChangedEventArgs e)
    {
        if (!refreshing) ShowRequest();
    }

    private void NavigateRecords(object sender, KeyEventArgs e)
    {
        if (sender is not DataGrid grid || grid.Items.Count == 0) return;
        if (Keyboard.Modifiers != ModifierKeys.None &&
            !(Keyboard.Modifiers == ModifierKeys.Control && e.Key is Key.Home or Key.End)) return;
        int index = e.Key switch
        {
            Key.Up => grid.SelectedIndex < 0 ? grid.Items.Count - 1 : Math.Max(0, grid.SelectedIndex - 1),
            Key.Down => Math.Min(grid.Items.Count - 1, grid.SelectedIndex + 1),
            Key.Home => 0,
            Key.End => grid.Items.Count - 1,
            _ => -1
        };
        if (index < 0) return;
        var column = grid.CurrentColumn;
        grid.SelectedItem = grid.Items[index];
        RestoreGridPosition(grid, column, true);
        e.Handled = true;
    }

    private static void RestoreGridPosition(DataGrid grid, DataGridColumn? column, bool focus, bool revealSelection = true)
    {
        if (grid.SelectedItem is not { } item)
        {
            if (focus) grid.Focus();
            return;
        }
        column ??= grid.Columns.Where(candidate => candidate.Visibility == Visibility.Visible)
            .OrderBy(candidate => candidate.DisplayIndex).FirstOrDefault();
        if (column is null) return;
        grid.CurrentCell = new DataGridCellInfo(item, column);
        if (!focus) return;
        if (!revealSelection)
        {
            grid.Focus();
            return;
        }
        grid.ScrollIntoView(item, column);
        grid.UpdateLayout();
        if (column.GetCellContent(item)?.Parent is DataGridCell cell) cell.Focus();
        else grid.Focus();
    }

    private void OpenEventFilter(object sender, RoutedEventArgs e)
    {
        EventFilterMenu.PlacementTarget = EventFilterButton;
        EventFilterMenu.IsOpen = true;
    }

    private void OpenCaptureOptions(object sender, RoutedEventArgs e)
    {
        CaptureOptionsMenu.PlacementTarget = CaptureOptionsButton;
        CaptureOptionsMenu.IsOpen = true;
    }

    private void CaptureBufferChanged(object sender, RoutedEventArgs e)
    {
        if (sender is not MenuItem item) return;
        (captureBufferSizeMB, captureQueueCapacity) = item == StandardBuffers ? (64, 4096)
            : item == LargeBuffers ? (256, 65536) : (128, 32768);
        StandardBuffers.IsChecked = item == StandardBuffers;
        LargerBuffers.IsChecked = item == LargerBuffers;
        LargeBuffers.IsChecked = item == LargeBuffers;
    }

    private void EventFilterOpened(object sender, RoutedEventArgs e)
    {
        while (EventFilterMenu.Items.Count > 3) EventFilterMenu.Items.RemoveAt(3);
        var known = new HashSet<string>(StringComparer.Ordinal);
        foreach (var (group, names) in TraceEventCatalog.Groups)
        {
            AddGroup(group, names.Order(StringComparer.Ordinal));
            known.UnionWith(names);
        }
        var other = eventNames.Where(name => !known.Contains(name)).ToArray();
        if (other.Length > 0) AddGroup("Other", other);

        void AddGroup(string header, IEnumerable<string> names)
        {
            var group = new MenuItem { Header = header, StaysOpenOnClick = true };
            foreach (var name in names)
            {
                var item = new MenuItem
                {
                    Header = name, Tag = name, IsCheckable = true, StaysOpenOnClick = true,
                    IsChecked = includedEventNames is null || includedEventNames.Contains(name)
                };
                item.Click += EventTypeChanged;
                group.Items.Add(item);
            }
            EventFilterMenu.Items.Add(group);
        }
    }

    private void EventTypeChanged(object sender, RoutedEventArgs e)
    {
        if (sender is not MenuItem { Tag: string name } item) return;
        includedEventNames ??= new(eventNames, StringComparer.Ordinal);
        if (item.IsChecked) includedEventNames.Add(name);
        else includedEventNames.Remove(name);
        if (eventNames.All(includedEventNames.Contains)) includedEventNames = null;
        ApplyEventFilter();
    }

    private void SelectAllEvents(object sender, RoutedEventArgs e)
    {
        includedEventNames = null;
        UpdateEventChecks();
        ApplyEventFilter();
    }

    private void ClearEventSelection(object sender, RoutedEventArgs e)
    {
        includedEventNames = new(StringComparer.Ordinal);
        UpdateEventChecks();
        ApplyEventFilter();
    }

    private void UpdateEventChecks()
    {
        foreach (var item in EventFilterMenu.Items.OfType<MenuItem>().SelectMany(group => group.Items.OfType<MenuItem>()))
            if (item.Tag is string name)
                item.IsChecked = includedEventNames is null || includedEventNames.Contains(name);
    }

    private void ApplyEventFilter()
    {
        var selected = EventsGrid.SelectedItem as TraceRecord;
        var column = EventsGrid.CurrentColumn;
        bool focused = EventsGrid.IsKeyboardFocusWithin;
        var events = timelineEvents.Where(record =>
            includedEventNames is null || includedEventNames.Contains(record.Name)).ToArray();
        bool wasRefreshing = refreshing;
        refreshing = true;
        EventsGrid.ItemsSource = new ListCollectionView(events);
        EventsGrid.SelectedItem = selected is not null && events.Contains(selected) ? selected : null;
        RestoreGridPosition(EventsGrid, column, focused, revealSelection: false);
        refreshing = wasRefreshing;
        if (EventsGrid.SelectedItem is null) ClearEventDetails();
        EventFilterLabel.Text = includedEventNames is null ? "All events"
            : includedEventNames.Count == 0 ? "No events" : $"{includedEventNames.Count} event types";
        EventFilterCount.Text = $"{events.Length:N0} / {timelineEvents.Length:N0}";
    }

    private void ShowRequest()
    {
        var request = RequestsGrid.SelectedItem as RequestTrace;
        var step = TokensList.SelectedItem as TokenStep;
        refreshing = true;
        var events = request is null ? [] : store.EventsFor(request).ToArray();
        timelineEvents = events;
        EventIdColumn.Binding = new Binding { Converter = new EventSequenceConverter(events), Mode = BindingMode.OneWay };
        eventNames.UnionWith(events.Select(record => record.Name));
        ApplyEventFilter();
        TokensList.ItemsSource = request is null ? null : new ListCollectionView(request.Tokens.Values.ToArray());
        TokensList.SelectedItem = step is not null && request?.Tokens.Values.Contains(step) == true
            ? step : request?.Tokens.Values.FirstOrDefault();
        RequestWarning.Text = request?.Warning ?? "";
        FileIoStatus.Visibility = request?.Loading == true || !store.FileIo.HasModelPaths && store.FileIo.Operations.Count > 0
            ? Visibility.Visible : Visibility.Collapsed;
        FileIoStatus.Text = request?.Loading == true && request.LoadStart is not null &&
            (request.LoadStart.Get("WeightsPath").Length > 0 || request.LoadStart.Get("WeightsNativePath").Length > 0)
            ? $"{events.Count(record => record.IsFileIo)} model-file operations in this timeline. " +
              "Matched by full file path and PID when known, not by activity ID or individual tensor. " +
              "Opens are attempts; read sizes are requested bytes. Clear events releases completed load history."
            : "Model tensor path not captured. Start capture before the server with loading keyword 0x1 and Windows File I/O enabled.";
        Settings.Text = request?.Settings ?? "";
        bool head = request?.IsHead == true;
        bool decision = request?.IsDecision == true;
        var capture = decision ? request!.Decisions.Input : head ? request!.Head.Input : request?.Prompt;
        PromptTab.Header = head || decision ? "Input text" : "Rendered prompt";
        CopyPromptButton.Content = head || decision ? "Copy input" : "Copy prompt";
        System.Windows.Automation.AutomationProperties.SetName(PromptText,
            decision ? "Shared decision input" : head ? "Raw text-head input" : "Rendered model prompt");
        var prompt = capture?.DisplayText ?? "";
        if (PromptText.Text != prompt) PromptText.Text = prompt;
        PromptStatus.Text = capture?.Status ?? "Select a request to inspect its rendered prompt or input.";
        CopyPromptButton.IsEnabled = prompt.Length > 0;
        TokenOutputPanel.Visibility = head || decision ? Visibility.Collapsed : Visibility.Visible;
        HeadOutputPanel.Visibility = head ? Visibility.Visible : Visibility.Collapsed;
        DecisionOutputPanel.Visibility = decision ? Visibility.Visible : Visibility.Collapsed;
        OutputHeading.Text = decision ? "03   DECISIONS" : !head ? "03   TOKEN SELECTION" : request!.IsScore ? "03   SCALAR SCORE"
            : request.Head.Kind == "embedding" || request.HttpStart?.Get("Path") == "/v1/embeddings"
                ? "03   EMBEDDING OUTPUT" : "03   HEAD OUTPUT";
        System.Windows.Automation.AutomationProperties.SetName(TokenSelectionPanel,
            decision ? "Decision output" : head ? "Text head output" : "Token selection");
        if (head) ShowHead(request!);
        else
        {
            HeadValuesGrid.ItemsSource = null;
            HeadScalarText.Clear();
            HeadOutputStatus.Text = "";
            HeadDetails.Document.Blocks.Clear();
            displayedHeadDetails = null;
        }
        if (decision)
        {
            var selectedQuestion = DecisionQuestions.SelectedItem as DecisionQuestionCapture;
            DecisionQuestions.ItemsSource = new ListCollectionView(request!.Decisions.Questions.Values.ToArray());
            DecisionQuestions.SelectedItem = selectedQuestion is not null &&
                request.Decisions.Questions.Values.Contains(selectedQuestion) ? selectedQuestion :
                request.Decisions.Questions.Values.FirstOrDefault();
            ShowDecision();
        }
        else
        {
            DecisionQuestions.ItemsSource = null;
            DecisionCandidatesGrid.ItemsSource = null;
            DecisionDetails.Clear();
        }
        refreshing = false;
        if (EventsGrid.SelectedItem is null) ClearEventDetails();
        else if (EventsGrid.SelectedItem is TraceRecord selected && selected.Name.StartsWith("KvCache", StringComparison.Ordinal))
            ShowEventDetails(selected);
        ShowToken();
    }

    private void ShowHead(RequestTrace request)
    {
        var head = request.Head;
        HeadScalarPanel.Visibility = request.IsScore ? Visibility.Visible : Visibility.Collapsed;
        HeadValuesPanel.Visibility = HeadSplitter.Visibility = request.IsScore ? Visibility.Collapsed : Visibility.Visible;
        Grid.SetColumnSpan(HeadDetailsBorder, request.IsScore ? 3 : 1);
        HeadScalarText.Text = head.Scalar?.ToString("G17", CultureInfo.InvariantCulture) ?? "(not captured / unavailable)";
        HeadOutputStatus.Text = head.Status;
        if (HeadValuesGrid.ItemsSource is not ListCollectionView view || !ReferenceEquals(view.SourceCollection, head.Rows))
        {
            var dimension = (HeadValuesGrid.SelectedItem as HeadValueRow)?.Dimension;
            var column = HeadValuesGrid.CurrentColumn;
            bool focused = HeadValuesGrid.IsKeyboardFocusWithin;
            HeadValuesGrid.ItemsSource = new ListCollectionView(head.Rows as System.Collections.IList ?? head.Rows.ToArray());
            HeadValuesGrid.SelectedItem = head.Rows.FirstOrDefault(row => row.Dimension == dimension);
            RestoreGridPosition(HeadValuesGrid, column, focused);
        }

        var sections = head.DetailSections;
        var text = string.Join("\n", sections.SelectMany(section => new[] { section.Title }
            .Concat(section.Fields.Select(field => $"{field.Label}: {field.Value}"))));
        if (text == displayedHeadDetails) return;
        displayedHeadDetails = text;
        RenderDetails(HeadDetails, sections);
    }

    private void DecisionSelected(object sender, SelectionChangedEventArgs e)
    {
        if (!refreshing) ShowDecision();
    }

    private void ShowDecision()
    {
        var question = DecisionQuestions.SelectedItem as DecisionQuestionCapture;
        string details = question?.Details ?? "No decision questions captured. Enable inference summaries and token diagnostics.";
        if (DecisionDetails.Text != details) DecisionDetails.Text = details;
        var index = (DecisionCandidatesGrid.SelectedItem as DecisionCandidateRow)?.Index;
        var column = DecisionCandidatesGrid.CurrentColumn;
        bool focused = DecisionCandidatesGrid.IsKeyboardFocusWithin;
        var rows = question?.Rows.ToArray() ?? [];
        DecisionCandidatesGrid.ItemsSource = new ListCollectionView(rows);
        DecisionCandidatesGrid.SelectedItem = rows.FirstOrDefault(row => row.Index == index);
        RestoreGridPosition(DecisionCandidatesGrid, column, focused);
    }

    private void EventSelected(object sender, SelectionChangedEventArgs e)
    {
        if (refreshing || EventsGrid.SelectedItem is not TraceRecord record) return;
        ShowEventDetails(record);
        var index = record.Integer("OutputIndex");
        if (index is not null && RequestsGrid.SelectedItem is RequestTrace request &&
            request.Tokens.TryGetValue(index.Value, out var token))
        {
            refreshing = true;
            TokensList.SelectedItem = token;
            refreshing = false;
            TokensList.ScrollIntoView(token);
            ShowToken();
        }
    }

    private void ClearEventDetails()
    {
        GeneralDetails.Document.Blocks.Clear();
        EventDetails.Document.Blocks.Clear();
        displayedEvent = null;
    }

    private void ShowEventDetails(TraceRecord record)
    {
        var request = RequestsGrid.SelectedItem as RequestTrace;
        bool cache = record.Name.StartsWith("KvCache", StringComparison.Ordinal);
        var cacheTrace = cache ? request?.CacheFor(record) : null;
        int revision = cacheTrace?.Revision ?? -1;
        bool sameEvent = ReferenceEquals(displayedEvent, record);
        if (sameEvent && displayedCacheRevision == revision) return;
        displayedEvent = record;
        displayedCacheRevision = revision;
        if (!sameEvent) RenderDetails(GeneralDetails,
        [
            new("General",
            [
                new("Name", record.Name),
                new("Source", record.IsFileIo ? record.Get("Source") : "Token Trail"),
                new("UTC timestamp", record.Timestamp.ToString("O", CultureInfo.InvariantCulture)),
                new("Trace time (ms)", record.RelativeMs.ToString("F3", CultureInfo.InvariantCulture)),
                new("Process ID", record.ProcessId.ToString(CultureInfo.InvariantCulture)),
                new("Thread ID", record.ThreadId.ToString(CultureInfo.InvariantCulture))
            ]),
            new("Correlation",
            [
                new("Activity ID", record.ActivityId.ToString()),
                new("Related activity ID", record.RelatedActivityId.ToString())
            ])
        ]);
        List<DetailSection> sections =
        [
            new("Properties", record.Fields.Select(pair => new DetailField(pair.Key, record.DisplayValue(pair.Key))).ToArray())
        ];
        if (cacheTrace is not null) sections.AddRange(cacheTrace.Describe(record));
        RenderDetails(EventDetails, sections, preserveScroll: sameEvent);
    }

    private void TokenSelected(object sender, SelectionChangedEventArgs e)
    {
        if (refreshing) return;
        ShowToken();
        if (TokensList.SelectedItem is TokenStep token && token.Sampling is not null &&
            EventsGrid.Items.Contains(token.Sampling))
        {
            DetailsTabs.SelectedIndex = 0;
            EventsGrid.SelectedItem = token.Sampling;
            EventsGrid.ScrollIntoView(token.Sampling);
        }
    }

    private void ShowToken()
    {
        var token = TokensList.SelectedItem as TokenStep;
        CandidatesGrid.ItemsSource = token is null ? null : new ListCollectionView(token.Rows.ToArray());
        RandomDrawLabel.Text = token?.RandomDrawDetails ?? "Random draw (u): no token selected.";
        var text = token?.SelectionDetails ?? "Select a token. Enable token diagnostics for logits and sampler details.";
        if (text == displayedTokenDetails) return;
        displayedTokenDetails = text;
        if (token is null)
        {
            SelectionDetails.Document.Blocks.Clear();
            SelectionDetails.Document.Blocks.Add(new Paragraph(new Run(text)));
            return;
        }
        RenderDetails(SelectionDetails, token.DetailSections);
    }

    private static void RenderDetails(RichTextBox view, IEnumerable<DetailSection> sections, bool preserveScroll = false)
    {
        double vertical = view.VerticalOffset, horizontal = view.HorizontalOffset;
        var document = view.Document;
        document.Blocks.Clear();
        foreach (var section in sections)
        {
            var heading = new Paragraph(new Run(section.Title.ToUpperInvariant()))
            {
                FontWeight = FontWeights.SemiBold,
                Margin = new Thickness(0, document.Blocks.Count == 0 ? 0 : 12, 0, 8)
            };
            heading.SetResourceReference(TextElement.ForegroundProperty, "MutedBrush");
            document.Blocks.Add(heading);
            foreach (var field in section.Fields)
            {
                var paragraph = new Paragraph { Margin = new Thickness(0, 0, 0, 8) };
                paragraph.Inlines.Add(new Bold(new Run(field.Label + ":")));
                paragraph.Inlines.Add(new Run(" " + field.Value) { FontFamily = new FontFamily("Consolas") });
                document.Blocks.Add(paragraph);
            }
        }
        if (preserveScroll)
        {
            view.UpdateLayout();
            view.ScrollToVerticalOffset(vertical);
            view.ScrollToHorizontalOffset(horizontal);
        }
        else view.ScrollToHome();
    }

    private void CopyPrompt(object sender, RoutedEventArgs e)
    {
        if (PromptText.Text.Length == 0) return;
        try { Clipboard.SetText(PromptText.Text); }
        catch (ExternalException) { PromptStatus.Text += " Clipboard is busy; select the text and retry copying."; }
    }

    private void UpdateTitleBar()
    {
        var handle = new WindowInteropHelper(this).Handle;
        if (handle == 0) return;
        int dark = 0;
        DwmSetWindowAttribute(handle, 20, ref dark, sizeof(int));
    }

    [DllImport("dwmapi.dll")]
    private static extern int DwmSetWindowAttribute(nint window, int attribute, ref int value, int size);

    private async void CloseMonitor(object? sender, CancelEventArgs e)
    {
        if (closing) return;
        e.Cancel = true;
        IsEnabled = false;
        timer.Stop();
        if (input is not null)
        {
            await Task.Run(input.Stop);
            await input.Completion;
            input.Dispose();
        }
        closing = true;
        Close();
    }
}
