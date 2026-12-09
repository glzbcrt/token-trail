using System.Globalization;
using System.Windows.Data;

namespace TokenTrail.ModelMonitor;

public sealed class EventSequenceConverter : IValueConverter
{
    private readonly Dictionary<TraceRecord, int> ids = new(ReferenceEqualityComparer.Instance);

    public EventSequenceConverter(IEnumerable<TraceRecord> records)
    {
        int index = 0;
        foreach (var record in records) ids.TryAdd(record, ++index);
    }

    public object Convert(object value, Type targetType, object parameter, CultureInfo culture) =>
        value is TraceRecord record && ids.TryGetValue(record, out var id) ? id : "";

    public object ConvertBack(object value, Type targetType, object parameter, CultureInfo culture) =>
        throw new NotSupportedException();
}
