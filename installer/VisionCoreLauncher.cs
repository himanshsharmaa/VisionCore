using System;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.NetworkInformation;
using System.Net.Sockets;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Windows.Forms;

[assembly: AssemblyTitle("VisionCore")]
[assembly: AssemblyDescription("VisionCore - Real-Time Safety Monitor Launcher")]
[assembly: AssemblyProduct("VisionCore")]
[assembly: AssemblyVersion("1.2.1.0")]

namespace VisionCoreLauncher
{
    internal static class Program
    {
        private static Process _childProcess;
        private static volatile bool _shuttingDown;

        private delegate bool ConsoleCtrlDelegate(int ctrlType);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool SetConsoleCtrlHandler(ConsoleCtrlDelegate handler, bool add);

        private static bool OnConsoleEvent(int ctrlType)
        {
            _shuttingDown = true;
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

        private static bool CanBindAddress(IPAddress address, int port)
        {
            TcpListener listener = null;
            try
            {
                listener = new TcpListener(address, port);
                listener.ExclusiveAddressUse = true;
                listener.Start();
                return true;
            }
            catch (SocketException)
            {
                return false;
            }
            catch
            {
                return false;
            }
            finally
            {
                if (listener != null)
                {
                    try { listener.Stop(); } catch { }
                }
            }
        }

        private static bool IsPortAvailable(int port)
        {
            try
            {
                IPEndPoint[] listeners = IPGlobalProperties.GetIPGlobalProperties().GetActiveTcpListeners();
                foreach (IPEndPoint ep in listeners)
                {
                    if (ep.Port == port)
                    {
                        return false;
                    }
                }
            }
            catch
            {
                // Fall back to socket bind checks
            }

            if (!CanBindAddress(IPAddress.Any, port) || !CanBindAddress(IPAddress.Loopback, port))
            {
                return false;
            }
            if (Socket.OSSupportsIPv6)
            {
                if (!CanBindAddress(IPAddress.IPv6Any, port) || !CanBindAddress(IPAddress.IPv6Loopback, port))
                {
                    return false;
                }
            }
            return true;
        }

        private static int FindAvailablePort(int preferredPort, int maxPort)
        {
            for (int port = preferredPort; port <= maxPort; port++)
            {
                if (IsPortAvailable(port))
                {
                    return port;
                }
            }
            return preferredPort;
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

            int selectedPort = FindAvailablePort(8501, 8520);

            try
            {
                Console.Title = string.Format(
                    "VisionCore - Real-Time Safety Monitor (Port {0} - Close window to stop)",
                    selectedPort
                );
            }
            catch
            {
                // Safe fallback if launched without an attached console handle
            }

            Console.WriteLine("============================================================");
            Console.WriteLine("  VisionCore - Real-Time Safety Monitor");
            if (selectedPort != 8501)
            {
                Console.WriteLine("  Port 8501 is busy; selected open port {0}.", selectedPort);
            }
            Console.WriteLine("  Launching dashboard at http://localhost:{0} ...", selectedPort);
            Console.WriteLine("  Keep this window open while using VisionCore.");
            Console.WriteLine("  Close this window (or press Ctrl+C) to stop the server.");
            Console.WriteLine("============================================================");

            SetConsoleCtrlHandler(new ConsoleCtrlDelegate(OnConsoleEvent), true);
            AppDomain.CurrentDomain.ProcessExit += delegate
            {
                _shuttingDown = true;
                TryTerminateChild();
            };

            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = pythonExe;
            psi.Arguments = string.Format(
                "-m streamlit run \"{0}\" --server.port {1} --server.headless false",
                appScript,
                selectedPort
            );
            psi.WorkingDirectory = baseDir;
            psi.UseShellExecute = false;
            psi.EnvironmentVariables.Remove("PYTHONHOME");
            psi.EnvironmentVariables.Remove("PYTHONPATH");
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
                int exitCode = _childProcess.ExitCode;
                if (exitCode != 0 && !_shuttingDown)
                {
                    Console.WriteLine();
                    Console.WriteLine("[ERROR] VisionCore exited with code {0}.", exitCode);
                    if (!Console.IsInputRedirected)
                    {
                        Console.WriteLine("Press Enter to close this window...");
                        try { Console.ReadLine(); } catch { }
                    }
                }
                return exitCode;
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
