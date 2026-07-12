using System;
using System.Configuration;
using System.Diagnostics;
using System.IO;
using System.Threading.Tasks;

namespace interfaz_tfg.Services
{
    public class PythonPipelineService
    {
        private const int PipelineTimeoutMilliseconds = 30 * 60 * 1000;

        public string RunPreprocessPipeline(int consultaId, string audioPath)
        {
            var appRoot = AppDomain.CurrentDomain.BaseDirectory;

            var projectRoot = Directory.GetParent(
                appRoot.TrimEnd(
                    Path.DirectorySeparatorChar,
                    Path.AltDirectorySeparatorChar
                )
            ).FullName;

            var pythonExe = Path.Combine(
                projectRoot,
                ".venv",
                "Scripts",
                "python.exe"
            );

            var scriptPath = Path.Combine(
                appRoot,
                "PythonScripts",
                "pipeline_preprocess.py"
            );

            var hfToken =
                ConfigurationManager.AppSettings["HuggingFaceToken"];

            if (!File.Exists(pythonExe))
            {
                throw new FileNotFoundException(
                    "No se encontró el ejecutable del entorno virtual.",
                    pythonExe
                );
            }

            if (!File.Exists(scriptPath))
            {
                throw new FileNotFoundException(
                    "No se encontró el script del pipeline.",
                    scriptPath
                );
            }

            if (!File.Exists(audioPath))
            {
                throw new FileNotFoundException(
                    "No se encontró el audio de entrada.",
                    audioPath
                );
            }

            if (string.IsNullOrWhiteSpace(hfToken) ||
                hfToken == "YOUR_HUGGINGFACE_TOKEN")
            {
                throw new ConfigurationErrorsException(
                    "No se ha configurado el token de Hugging Face en Web.config."
                );
            }

            var outputDir = Path.Combine(
                Path.GetTempPath(),
                "TFG_Oncologia",
                "consultas",
                consultaId.ToString()
            );

            Directory.CreateDirectory(outputDir);

            var outputJsonPath = Path.Combine(
                outputDir,
                "pipeline_result.json"
            );

            var arguments =
                $"\"{scriptPath}\" " +
                $"--audio \"{audioPath}\" " +
                $"--out \"{outputJsonPath}\" " +
                $"--model small " +
                $"--hf_token \"{hfToken}\"";

            Debug.WriteLine("AppRoot: " + appRoot);
            Debug.WriteLine("ProjectRoot: " + projectRoot);
            Debug.WriteLine("PythonExe: " + pythonExe);
            Debug.WriteLine("ScriptPath: " + scriptPath);
            Debug.WriteLine("AudioPath: " + audioPath);
            Debug.WriteLine("OutputJsonPath: " + outputJsonPath);
            Debug.WriteLine("Pipeline iniciado: " + DateTime.Now);

            var psi = new ProcessStartInfo
            {
                FileName = pythonExe,
                Arguments = arguments,
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true
            };

            // Facilita la escritura inmediata de mensajes desde Python.
            psi.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";

            using (var process = new Process())
            {
                process.StartInfo = psi;

                if (!process.Start())
                {
                    throw new InvalidOperationException(
                        "No se pudo iniciar el proceso Python."
                    );
                }

                Task<string> stdoutTask =
                    process.StandardOutput.ReadToEndAsync();

                Task<string> stderrTask =
                    process.StandardError.ReadToEndAsync();

                bool finished = process.WaitForExit(
                    PipelineTimeoutMilliseconds
                );

                if (!finished)
                {
                    try
                    {
                        process.Kill();
                    }
                    catch
                    {
                        // El proceso puede haber terminado justo antes.
                    }

                    throw new TimeoutException(
                        "El pipeline superó el tiempo máximo de 30 minutos."
                    );
                }

                // Asegura que el proceso y los búferes han terminado.
                process.WaitForExit();

                Task.WaitAll(stdoutTask, stderrTask);

                var stdout = stdoutTask.Result;
                var stderr = stderrTask.Result;

                Debug.WriteLine(
                    "Pipeline terminado: " +
                    DateTime.Now +
                    " | ExitCode: " +
                    process.ExitCode
                );

                Debug.WriteLine("STDOUT:\n" + stdout);
                Debug.WriteLine("STDERR:\n" + stderr);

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
            {
                throw new FileNotFoundException(
                    "El proceso terminó, pero no se generó el JSON de salida.",
                    outputJsonPath
                );
            }

            return outputJsonPath;
        }
    }
}