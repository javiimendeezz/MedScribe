using System;
using System.Configuration;
using System.Diagnostics;
using System.IO;

namespace interfaz_tfg.Services
{
    public class PythonSummaryService
    {
        public string RunSummaryPipeline(
            int consultaId,
            string patientSpeaker)
        {
            var appRoot = AppDomain.CurrentDomain.BaseDirectory;
            var projectRoot = Directory.GetParent(appRoot.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar)).FullName;

            var pythonExe = Path.Combine(
                projectRoot,
                ".venv",
                "Scripts",
                "python.exe"
            );

            var scriptPath = Path.Combine(
                appRoot,
                "PythonScripts",
                "extractive_summary.py"
            );

            var consultaFolder = Path.Combine(
                Path.GetTempPath(),
                "TFG_Oncologia",
                "consultas",
                consultaId.ToString()
            );

            var pipelineJson = Path.Combine(
                consultaFolder,
                "pipeline_result.json"
            );

            var summaryFolder = Path.Combine(
                consultaFolder,
                "summary"
            );

            Directory.CreateDirectory(summaryFolder);

            var psi = new ProcessStartInfo
            {
                FileName = pythonExe,
                Arguments =
                    $"\"{scriptPath}\" " +
                    $"--source whisperx " +
                    $"--input \"{pipelineJson}\" " +
                    $"--speaker {patientSpeaker} " +
                    $"--method hybrid " +
                    $"--alpha 0.3 " +
                    $"--top_k_mode ratio " +
                    $"--summary_ratio 0.25 " +
                    $"--min_k 3 " +
                    $"--max_k 8 " +
                    $"--out_dir \"{summaryFolder}\"",

                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true
            };

            using (var process = Process.Start(psi))
            {
                string stdout = process.StandardOutput.ReadToEnd();
                string stderr = process.StandardError.ReadToEnd();

                process.WaitForExit();

                if (process.ExitCode != 0)
                    throw new Exception(
                        stdout + Environment.NewLine + stderr
                    );
            }

            return Path.Combine(
                summaryFolder,
                "hybrid_summary.json"
            );
        }
    }
}