using System.Globalization;
using System.Windows.Data;

namespace TokenTrail.ModelMonitor;

public sealed class DecimalDisplayConverter : IValueConverter
{
    public object Convert(object value, Type targetType, object parameter, CultureInfo culture) =>
        value is double number && double.IsFinite(number) ? Format(number, culture) : value;

    public static string Format(double number, CultureInfo culture)
    {
        // Avoid scaling large values whose fractional precision is already coarse.
        var truncated = Math.Abs(number) < 1e15 ? Math.Truncate(number * 100000) / 100000 : number;
        return (truncated == 0 ? 0 : truncated).ToString("0.0####", culture);
    }

    public object ConvertBack(object value, Type targetType, object parameter, CultureInfo culture) =>
        throw new NotSupportedException();
}
