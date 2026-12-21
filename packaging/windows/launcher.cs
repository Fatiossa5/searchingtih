// Searchingtih.exe — small launcher that can be moved or copied anywhere (desktop, another folder).
//
// The application itself is a folder (app\Searchingtih.exe + app\_internal\); its executable cannot run
// without the files next to it. This launcher starts it:
//   1. from the "app" folder next to the launcher (the normal, unzipped/installed layout), and then
//      remembers that folder for the current user (HKCU\Software\Searchingtih, value InstallDir);
//   2. otherwise (the launcher was moved or copied elsewhere) from the remembered folder.
// Built by packaging/build_app.ps1 with the C# compiler of the .NET Framework that ships with Windows.
//
// The two messages below are the only user-facing text outside the i18n files: when the application
// cannot be found there is no application (and no translation file) to show them.
using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: System.Reflection.AssemblyTitle("Searchingtih")]
[assembly: System.Reflection.AssemblyProduct("Searchingtih")]

internal static class Launcher
{
    private const string KeyPath = @"Software\Searchingtih";
    private const string ValueName = "InstallDir";
    // Set for the started application: a launcher that finds it set was started by a launcher (for
    // example a copy of this file placed as app\Searchingtih.exe) and stops instead of looping.
    private const string GuardVariable = "SEARCHINGTIH_LAUNCHED";

    [STAThread]
    private static int Main(string[] args)
    {
        string self = Path.GetFullPath(Application.ExecutablePath);
        try
        {
            string target = Environment.GetEnvironmentVariable(GuardVariable) == "1" ? null : Find(self);
            if (target == null)
            {
                Fail(null);
                return 1;
            }
            var start = new ProcessStartInfo(target, Quote(args))
            {
                UseShellExecute = false,
                WorkingDirectory = Path.GetDirectoryName(target),
            };
            start.EnvironmentVariables[GuardVariable] = "1";
            Process.Start(start);
            return 0;
        }
        catch (Exception exc)       // e.g. the start was blocked: a message instead of a crash dialog
        {
            Fail(exc.Message);
            return 1;
        }
    }

    /// <summary>The application next to this launcher (then remembered), else the remembered one.</summary>
    private static string Find(string self)
    {
        string here = Path.GetDirectoryName(self);
        string target = AppIn(here);
        if (target != null)
        {
            Remember(here);
        }
        else
        {
            string remembered = Remembered();
            target = remembered == null ? null : AppIn(remembered);
        }
        // Never this file itself (a launcher copied over app\Searchingtih.exe would start itself).
        return target != null && !string.Equals(Path.GetFullPath(target), self, StringComparison.OrdinalIgnoreCase)
            ? target : null;
    }

    private static void Fail(string detail)
    {
        bool turkish = CultureInfo.CurrentUICulture.TwoLetterISOLanguageName == "tr";
        string text = turkish
            ? "Searchingtih uygulama klasörü bulunamadı.\n\nSearchingtih klasöründeki Searchingtih.exe dosyasını bir kez açın; ondan sonra bu dosyayı istediğiniz yere taşıyabilir ya da kopyalayabilirsiniz."
            : "The Searchingtih application folder was not found.\n\nOpen Searchingtih.exe inside the Searchingtih folder once; after that you can move or copy this file anywhere.";
        MessageBox.Show(detail == null ? text : text + "\n\n" + detail, "Searchingtih",
                        MessageBoxButtons.OK, MessageBoxIcon.Error);
    }

    /// <summary>The application executable inside <paramref name="folder"/>\app, or null.</summary>
    private static string AppIn(string folder)
    {
        string exe = Path.Combine(Path.Combine(folder, "app"), "Searchingtih.exe");
        return File.Exists(exe) && Directory.Exists(Path.Combine(Path.Combine(folder, "app"), "_internal")) ? exe : null;
    }

    private static string Remembered()
    {
        try
        {
            using (RegistryKey key = Registry.CurrentUser.OpenSubKey(KeyPath))
            {
                string folder = key == null ? null : key.GetValue(ValueName) as string;
                // Only a local folder: a network path would make Windows contact that server.
                return folder != null && Path.IsPathRooted(folder) && !folder.StartsWith(@"\\") ? folder : null;
            }
        }
        catch (Exception)
        {
            return null;
        }
    }

    private static void Remember(string folder)
    {
        try
        {
            if (string.Equals(Remembered(), folder, StringComparison.OrdinalIgnoreCase))
            {
                return;
            }
            using (RegistryKey key = Registry.CurrentUser.CreateSubKey(KeyPath))
            {
                key.SetValue(ValueName, folder, RegistryValueKind.String);
            }
        }
        catch (Exception)
        {
            // Not remembering only matters for a moved launcher; the application still starts.
        }
    }

    /// <summary>Command-line arguments quoted the way the C runtime parses them back.</summary>
    private static string Quote(string[] args)
    {
        var line = new StringBuilder();
        foreach (string arg in args)
        {
            if (line.Length > 0)
            {
                line.Append(' ');
            }
            if (arg.Length > 0 && arg.IndexOfAny(new[] { ' ', '\t', '"' }) < 0)
            {
                line.Append(arg);
                continue;
            }
            line.Append('"');
            int backslashes = 0;
            foreach (char c in arg)
            {
                if (c == '\\')
                {
                    backslashes++;
                    continue;
                }
                line.Append('\\', c == '"' ? backslashes * 2 + 1 : backslashes);
                backslashes = 0;
                line.Append(c);
            }
            line.Append('\\', backslashes * 2);
            line.Append('"');
        }
        return line.ToString();
    }
}
