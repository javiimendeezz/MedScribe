using System;
using System.Diagnostics;
using System.IO;

namespace interfaz_tfg.Services
{
    public class PythonPipelineService
    {
        public string RunTestPipeline(int consultaId, string audioPath)
        {
            var appRoot = AppDomain.CurrentDomain.BaseDirectory;

            var scriptPath = Path.Combine(
                appRoot,
                "PythonScripts",
                "test_pipeline.py"
            );

            var outputDir = Path.Combine(
                Path.GetTempPath(),
                "TFG_Oncologia",
                "consultas",
                consultaId.ToString()
            );

            Directory.CreateDirectory(outputDir);

            var outputJsonPath = Path.Combine(outputDir, "pipeline_result.json");

            var psi = new ProcessStartInfo
            {
                FileName = "python",
                Arguments = $"\"{scriptPath}\" --audio \"{audioPath}\" --out \"{outputJsonPath}\"",
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true
            };

            using (var process = Process.Start(psi))
            {
                var stdout = process.StandardOutput.ReadToEnd();
                var stderr = process.StandardError.ReadToEnd();

                process.WaitForExit();

                if (process.ExitCode != 0)
                {
                    throw new Exception(
                        "Error ejecutando pipeline Python.\n\n" +
                        "STDOUT:\n" + stdout + "\n\n" +
                        "STDERR:\n" + stderr
                    );
                }
            }

            if (!File.Exists(outputJsonPath))
                throw new FileNotFoundException("No se generó el JSON de salida.", outputJsonPath);

            return outputJsonPath;
        }
    }
}