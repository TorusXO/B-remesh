using System;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Windows.Forms;

internal static class EngineSetup
{
    [STAThread]
    private static int Main(string[] args)
    {
        bool quiet = args.Length == 1 && args[0] == "--quiet";
        if (args.Length != 0 && !quiet)
            return 2;

        string location = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        string destination = Path.Combine(location, "Programs", "B-remesh");
        if (!quiet && MessageBox.Show(
                "Install the B-remesh engine for your Windows account?\n\n" + destination,
                "B-remesh Engine Setup", MessageBoxButtons.OKCancel, MessageBoxIcon.Question)
            != DialogResult.OK)
            return 2;

        string staging = destination + ".new-" + Guid.NewGuid().ToString("N");
        string previous = destination + ".previous-" + Guid.NewGuid().ToString("N");
        try
        {
            using (Stream data = Assembly.GetExecutingAssembly().GetManifestResourceStream("engine.zip"))
            using (var archive = new ZipArchive(data, ZipArchiveMode.Read))
                archive.ExtractToDirectory(staging);

            if (Directory.Exists(destination))
                Directory.Move(destination, previous);
            try
            {
                Directory.Move(staging, destination);
            }
            catch
            {
                if (Directory.Exists(previous))
                    Directory.Move(previous, destination);
                throw;
            }

            DeleteTemporaryFiles(previous);
            if (!quiet)
                MessageBox.Show("Engine installed. Install the add-on ZIP from Blender Preferences.",
                    "B-remesh Engine Setup", MessageBoxButtons.OK, MessageBoxIcon.Information);
            return 0;
        }
        catch (Exception error)
        {
            if (!quiet)
                MessageBox.Show(error.Message, "B-remesh Engine Setup",
                    MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        finally
        {
            DeleteTemporaryFiles(staging);
        }
    }

    private static void DeleteTemporaryFiles(string path)
    {
        try
        {
            if (Directory.Exists(path))
                Directory.Delete(path, true);
        }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
    }
}
