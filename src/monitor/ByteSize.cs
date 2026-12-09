using System.Globalization;

namespace TokenTrail.ModelMonitor;

public static class ByteSize
{
    public static string Format(ulong bytes)
    {
        string[] units = ["B", "kB", "MB", "GB"];
        decimal value = bytes;
        int unit = 0;
        while (value >= 1000 && unit < units.Length - 1)
        {
            value /= 1000;
            unit++;
        }
        if (decimal.Round(value, 2) >= 1000 && unit < units.Length - 1)
        {
            value /= 1000;
            unit++;
        }
        return $"{value.ToString("0.##", CultureInfo.InvariantCulture)} {units[unit]} " +
            $"({bytes.ToString("N0", CultureInfo.InvariantCulture)} bytes)";
    }
}
