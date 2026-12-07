using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Windows.Forms;

[assembly: AssemblyTitle("VisionCore")]
[assembly: AssemblyDescription("VisionCore Portable Viva - Real-Time Safety Monitor Launcher")]
[assembly: AssemblyProduct("VisionCore")]
[assembly: AssemblyVersion("1.1.0.0")]

namespace VisionCoreLauncher
{
    internal static class Program
    {
        private static Process _childProcess;

        private delegate bool ConsoleCtrlDelegate(int ctrlType);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool SetConsoleCtrlHandler(ConsoleCtrlDelegate handler, bool add);

        private static bool OnConsoleEvent(int ctrlType)
        {
            TryTerminateChild();
            return false;
        }

        private static void TryTerminateChild()
        {
            try
            {
                if (_childProcess != null && !_childProcess.HasExited)
                {
                    _childProcess.Kill();
                }
            }
            catch
            {
                // Ignore race during shutdown
            }
        }

        [STAThread]
        private static int Main(string[] args)
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string pythonExe = Path.Combine(baseDir, "runtime", "python.exe");
            string appScript = Path.Combine(baseDir, "viva_app.py");
            string modelFile = Path.Combine(baseDir, "models", "yolov8n.onnx");

            if (!File.Exists(pythonExe) || !File.Exists(appScript))
            {
                string msg = string.Format(
                    "VisionCore runtime files were not found in:\n{0}\n\n" +
                    "Please make sure you extracted the entire package or completed installation.",
                    baseDir
                );
                MessageBox.Show(msg, "VisionCore Launcher Error", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return 1;
            }

            if (!File.Exists(modelFile))
            {
                string msg = string.Format(
                    "Detection model was not found at:\n{0}",
                    modelFile
                );
                MessageBox.Show(msg, "VisionCore Model Missing", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return 1;
            }

            try
            {
                Console.Title = "VisionCore - Real-Time Safety Monitor (Close window to stop)";
            }
            catch
            {
                // Safe fallback if launched without an attached console handle
            }

            Console.WriteLine("============================================================");
            Console.WriteLine("  VisionCore - Real-Time Safety Monitor");
            Console.WriteLine("  Launching dashboard at http://localhost:8501 ...");
            Console.WriteLine("  Keep this window open while using VisionCore.");
            Console.WriteLine("  Close this window (or press Ctrl+C) to stop the server.");
            Console.WriteLine("============================================================");

            SetConsoleCtrlHandler(new ConsoleCtrlDelegate(OnConsoleEvent), true);
            AppDomain.CurrentDomain.ProcessExit += delegate { TryTerminateChild(); };

            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = pythonExe;
            psi.Arguments = string.Format(
                "-m streamlit run \"{0}\" --server.port 8501 --server.headless false",
                appScript
            );
            psi.WorkingDirectory = baseDir;
            psi.UseShellExecute = false;
            psi.EnvironmentVariables["PYTHONNOUSERSITE"] = "1";
            psi.EnvironmentVariables["PYTHONDONTWRITEBYTECODE"] = "1";
            psi.EnvironmentVariables["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false";

            try
            {
                _childProcess = Process.Start(psi);
                if (_childProcess == null)
                {
                    MessageBox.Show(
                        "Failed to start VisionCore Python runtime.",
                        "VisionCore Launcher Error",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error
                    );
                    return 1;
                }

                _childProcess.WaitForExit();
                return _childProcess.ExitCode;
            }
            catch (Exception ex)
            {
                MessageBox.Show(
                    "Unable to launch VisionCore:\n\n" + ex.Message,
                    "VisionCore Launcher Error",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return 1;
            }
        }
    }
}
