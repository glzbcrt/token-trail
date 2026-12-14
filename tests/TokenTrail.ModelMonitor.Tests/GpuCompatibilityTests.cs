namespace TokenTrail.ModelMonitor.Tests;

public class GpuCompatibilityTests
{
    private static GpuDevice Supported => new("Test NVIDIA GPU", 8, 6, 12UL * 1024 * 1024 * 1024, 13050);

    [Fact]
    public void StandardReleaseAcceptsAmpereAdaAndNewerDevices()
    {
        foreach (var (major, minor) in new[] { (8, 6), (8, 9), (9, 0), (12, 0) })
            Assert.Null(GpuCompatibility.Check(() => Supported with { Major = major, Minor = minor }));
    }

    [Fact]
    public void WarnsForOlderArchitecturesEvenWhenMemoryIsSufficient()
    {
        foreach (var (major, minor) in new[] { (7, 5), (8, 0) })
            Assert.Contains("8.6 or newer",
                GpuCompatibility.Check(() => Supported with { Major = major, Minor = minor }));
    }

    [Fact]
    public void WarnsForOldDriverAndInsufficientDefaultWorkloadMemory()
    {
        Assert.Contains("driver", GpuCompatibility.Check(() => Supported with { DriverVersion = 12090 }));
        Assert.Contains("--bf16", GpuCompatibility.Check(() =>
            Supported with { TotalBytes = GpuCompatibility.DefaultWorkloadBytes - 1 }));
        Assert.Null(GpuCompatibility.Check(() => Supported with { TotalBytes = GpuCompatibility.DefaultWorkloadBytes }));
    }

    [Fact]
    public void MissingOrUnusableDriverProducesWarningInsteadOfThrowing()
    {
        foreach (var error in new Exception[] {
            new DllNotFoundException(), new EntryPointNotFoundException(),
            new BadImageFormatException(), new InvalidOperationException("No CUDA GPU was detected.") })
        {
            string? warning = GpuCompatibility.Check(() => throw error);
            Assert.Contains("Cannot verify", warning);
            Assert.Contains("NVIDIA driver", warning);
        }
    }
}
