using System.Globalization;

namespace TokenTrail.ModelMonitor.Tests;

public class EventSequenceTests
{
    [Fact]
    public void EventIdsStayWithEventsWhenFilteredOrSorted()
    {
        var prototype = Record();
        var records = Enumerable.Range(0, 3).Select(_ => prototype with { }).ToArray();
        var sequence = new EventSequenceConverter(records);
        Assert.Equal(new object[] { 1, 2, 3 }, records.Select(record => Id(sequence, record)));
        Assert.Equal(new object[] { 3, 1 }, new[] { records[2], records[0] }.Select(record => Id(sequence, record)));
    }

    [Fact]
    public void EachRequestHasItsOwnSequenceIncludingSharedFileEvents()
    {
        var shared = Record() with { IsFileIo = true };
        var first = new EventSequenceConverter([Record(), shared]);
        var second = new EventSequenceConverter([shared, Record()]);
        Assert.Equal(2, Id(first, shared));
        Assert.Equal(1, Id(second, shared));
    }

    private static object Id(EventSequenceConverter sequence, TraceRecord record) =>
        sequence.Convert(record, typeof(int), null!, CultureInfo.InvariantCulture);

    private static TraceRecord Record() =>
        new(DateTime.UnixEpoch, 0, 1, 1, Guid.Empty, Guid.Empty, "HttpRequestStart", new Dictionary<string, string>());
}
