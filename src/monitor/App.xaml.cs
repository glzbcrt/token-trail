using System.Windows;

namespace TokenTrail.ModelMonitor;

public partial class App : Application
{
    protected override void OnStartup(StartupEventArgs e)
    {
        base.OnStartup(e);
        string? warning = GpuCompatibility.Check();
        if (warning is not null)
        {
            MessageBox.Show(warning + "\n\nThis is a local inference compatibility warning, not a requirement " +
                "for viewing traces. Model Monitor will still open and can inspect saved traces.\n\n" +
                "The inference server checks its selected GPU, compiled kernels, and currently available memory " +
                "against the actual --context-size and precision before loading the model.",
                "Token Trail - GPU compatibility warning", MessageBoxButton.OK, MessageBoxImage.Warning);
        }
    }
}
