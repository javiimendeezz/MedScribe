using System;
using System.Diagnostics;
using System.IO;
using System.Configuration;

namespace interfaz_tfg.Services
{
    public class PythonPipelineService
    {
        public string RunPreprocessPipeline(int consultaId, string audioPath)
        {
            var appRoot = AppDomain.CurrentDomain.BaseDirectory;
            var projectRoot = Directory.GetParent(appRoot.TrimEnd(Path.DirectorySeparatorChar)).FullName;

            var pythonExe = Path.Combine(
                projectRoot,
                ".venv",
                "Scripts",
                "python.exe"
            );
            var hfToken = ConfigurationManager.AppSettings["HuggingFaceToken"];


            var scriptPath = Path.Combine(
                appRoot,
                "PythonScripts",
                "pipeline_preprocess.py"
            );

            var outputDir = Path.Combine(
                Path.GetTempPath(),
                "TFG_Oncologia",
                "consultas",
                consultaId.ToString()
            );

            Directory.CreateDirectory(outputDir);

            var outputJsonPath = Path.Combine(outputDir, "pipeline_result.json");
            Debug.WriteLine("AppRoot: " + appRoot);
            Debug.WriteLine("ProjectRoot: " + projectRoot);
            Debug.WriteLine("PythonExe: " + pythonExe);
            Debug.WriteLine("Python existe: " + File.Exists(pythonExe));
            Debug.WriteLine("ScriptPath: " + scriptPath);
            Debug.WriteLine("Script existe: " + File.Exists(scriptPath));

            var psi = new ProcessStartInfo
            {
                FileName = pythonExe,
                Arguments =
                    $"\"{scriptPath}\" " +
                    $"--audio \"{audioPath}\" " +
                    $"--out \"{outputJsonPath}\" " +
                    $"--model small " +
                    $"--hf_token \"{hfToken}\"",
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