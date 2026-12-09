using System.Buffers.Binary;
using System.IO;
using System.Reflection.PortableExecutable;
using System.Resources;
using System.Windows.Media.Imaging;

namespace TokenTrail.ModelMonitor.Tests;

public class IconTests
{
    [Fact]
    public void ApplicationIconHasSharpSizesAndIsEmbeddedInTheExecutable()
    {
        var resources = new ResourceManager("TokenTrail.ModelMonitor.g", typeof(MainWindow).Assembly);
        using var icon = Assert.IsAssignableFrom<Stream>(resources.GetObject("assets/model-monitor.ico"));
        var decoded = BitmapDecoder.Create(icon, BitmapCreateOptions.PreservePixelFormat, BitmapCacheOption.OnLoad);
        int[] sizes = [16, 20, 24, 32, 40, 48, 64, 96, 128, 256];
        Assert.Equal(sizes, decoded.Frames.Select(frame => frame.PixelWidth).Order());
        Assert.All(decoded.Frames, frame => Assert.Equal(frame.PixelWidth, frame.PixelHeight));
        icon.Position = 0;
        using var source = new BinaryReader(icon);
        Assert.Equal(0, source.ReadUInt16());
        Assert.Equal(1, source.ReadUInt16());
        int count = source.ReadUInt16();

        using var executable = File.OpenRead(Path.Combine(AppContext.BaseDirectory, "TokenTrail.ModelMonitor.exe"));
        using var pe = new PEReader(executable);
        var directory = pe.GetSectionData(pe.PEHeaders.PEHeader!.ResourceTableDirectory.RelativeVirtualAddress)
            .GetContent().ToArray();
        var group = Resource(pe, directory, 14);
        Assert.Equal(count, BinaryPrimitives.ReadUInt16LittleEndian(group.AsSpan(4)));
        for (int index = 0; index < count; index++)
        {
            icon.Position = 6 + index * 16;
            var expected = source.ReadBytes(12);
            int offset = source.ReadInt32();
            Assert.Equal(expected, group.AsSpan(6 + index * 14, 12).ToArray());
            int id = BinaryPrimitives.ReadUInt16LittleEndian(group.AsSpan(18 + index * 14));
            int length = BinaryPrimitives.ReadInt32LittleEndian(expected.AsSpan(8));
            icon.Position = offset;
            Assert.Equal(source.ReadBytes(length), Resource(pe, directory, 3, id));
        }
    }

    private static byte[] Resource(PEReader pe, byte[] directory, int type, int? id = null)
    {
        int offset = Entry(directory, 0, type) & int.MaxValue;
        offset = Entry(directory, offset, id) & int.MaxValue;
        offset = Entry(directory, offset, null) & int.MaxValue;
        int address = BinaryPrimitives.ReadInt32LittleEndian(directory.AsSpan(offset));
        int length = BinaryPrimitives.ReadInt32LittleEndian(directory.AsSpan(offset + 4));
        return pe.GetSectionData(address).GetContent(0, length).ToArray();
    }

    private static int Entry(byte[] directory, int offset, int? id)
    {
        int count = BinaryPrimitives.ReadUInt16LittleEndian(directory.AsSpan(offset + 12)) +
            BinaryPrimitives.ReadUInt16LittleEndian(directory.AsSpan(offset + 14));
        for (int index = 0; index < count; index++)
        {
            int entry = offset + 16 + index * 8;
            int name = BinaryPrimitives.ReadInt32LittleEndian(directory.AsSpan(entry));
            if (id is null || name == id)
                return BinaryPrimitives.ReadInt32LittleEndian(directory.AsSpan(entry + 4));
        }
        throw new InvalidDataException($"Missing executable icon resource {id}.");
    }
}
