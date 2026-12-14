using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;

[assembly: InternalsVisibleTo("TokenTrail.ModelMonitor.Tests")]

namespace TokenTrail.ModelMonitor;

internal sealed record GpuDevice(string Name, int Major, int Minor, ulong TotalBytes, int DriverVersion);

internal static class GpuCompatibility
{
    // Default Qwen3-0.6B FP32/2048 resident allocations plus 64 MiB headroom.
    // Keep aligned with decoder_required_bytes in src/inference/transformer.cu.
    internal const ulong DefaultWorkloadBytes = 3_425_011_204;

    internal static string? Check(Func<GpuDevice>? probe = null)
    {
        try
        {
            var gpu = (probe ?? ReadDevice)();
            if (gpu.DriverVersion < 13000)
                return $"{gpu.Name}: the standard inference server requires a CUDA 13.x-compatible NVIDIA driver. " +
                    "Install a current NVIDIA driver.";
            if (gpu.Major < 8 || gpu.Major == 8 && gpu.Minor < 6)
                return $"{gpu.Name} has CUDA compute capability {gpu.Major}.{gpu.Minor}. " +
                    "The standard inference server requires compute capability 8.6 or newer.";
            if (gpu.TotalBytes < DefaultWorkloadBytes)
                return $"{gpu.Name} has {gpu.TotalBytes / 1073741824.0:F2} GiB of GPU memory. " +
                    $"The default Qwen3-0.6B FP32/2048-token workload needs approximately " +
                    $"{DefaultWorkloadBytes / 1073741824.0:F2} GiB, before CUDA context overhead. " +
                    "A smaller --context-size or --bf16 may fit.";
            return null;
        }
        catch (Exception exception) when (exception is DllNotFoundException or EntryPointNotFoundException
            or BadImageFormatException or InvalidOperationException)
        {
            return "Cannot verify a usable local NVIDIA CUDA GPU: " + exception.Message +
                " Install/update the NVIDIA driver and check that a CUDA GPU is available.";
        }
    }

    private static GpuDevice ReadDevice()
    {
        Verify(cuInit(0), "initialize the NVIDIA CUDA driver");
        Verify(cuDriverGetVersion(out int version), "read the CUDA driver version");
        Verify(cuDeviceGetCount(out int count), "enumerate CUDA GPUs");
        if (count == 0)
            throw new InvalidOperationException("No CUDA GPU was detected.");
        Verify(cuDeviceGet(out int device, 0), "select CUDA device 0");
        var name = new StringBuilder(256);
        Verify(cuDeviceGetName(name, name.Capacity, device), "read the GPU name");
        Verify(cuDeviceGetAttribute(out int major, 75, device), "read compute capability major");
        Verify(cuDeviceGetAttribute(out int minor, 76, device), "read compute capability minor");
        Verify(cuDeviceTotalMem_v2(out nuint total, device), "read total GPU memory");
        return new(name.ToString(), major, minor, (ulong)total, version);
    }

    private static void Verify(int status, string operation)
    {
        if (status != 0)
            throw new InvalidOperationException($"Could not {operation} (CUDA error {status}).");
    }

    [DllImport("nvcuda.dll", ExactSpelling = true), DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    private static extern int cuInit(uint flags);
    [DllImport("nvcuda.dll", ExactSpelling = true), DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    private static extern int cuDriverGetVersion(out int version);
    [DllImport("nvcuda.dll", ExactSpelling = true), DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    private static extern int cuDeviceGetCount(out int count);
    [DllImport("nvcuda.dll", ExactSpelling = true), DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    private static extern int cuDeviceGet(out int device, int ordinal);
    [DllImport("nvcuda.dll", ExactSpelling = true, CharSet = CharSet.Ansi),
        DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    private static extern int cuDeviceGetName(StringBuilder name, int length, int device);
    [DllImport("nvcuda.dll", ExactSpelling = true), DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    private static extern int cuDeviceGetAttribute(out int value, int attribute, int device);
    [DllImport("nvcuda.dll", ExactSpelling = true), DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    private static extern int cuDeviceTotalMem_v2(out nuint bytes, int device);
}
