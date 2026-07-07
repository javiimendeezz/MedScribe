using System;
using System.Diagnostics;
using System.IO;
using Newtonsoft.Json.Linq;

namespace interfaz_tfg.Services
{
    public class PythonFieldTranscriptionService
    {
        public string TranscribeFieldAudio(int consultaId, string fieldName, string audioPath)
        {
            var appRoot = AppDomain.CurrentDomain.BaseDirectory;

            var projectRoot = Directory.GetParent(
                appRoot.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar)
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
                "transcribe_field.py"
            );

            var outputDir = Path.Combine(
                Path.GetTempPath(),
                "TFG_Oncologia",
                "consultas",
                consultaId.ToString(),
                "dictation",
                fieldName
            );

            Directory.CreateDirectory(outputDir);

            var outputJsonPath = Path.Combine(outputDir, "field_transcription.json");

            var psi = new ProcessStartInfo
            {
                FileName = pythonExe,
                Arguments =
                    $"\"{scriptPath}\" " +
                    $"--audio \"{audioPath}\" " +
                    $"--out \"{outputJsonPath}\" " +
                    $"--model small",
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
                        "Error transcribiendo campo.\n\nSTDOUT:\n" +
                        stdout + "\n\nSTDERR:\n" + stderr
                    );
                }
            }

            if (!File.Exists(outputJsonPath))
                throw new FileNotFoundException("No se generó la transcripción del campo.", outputJsonPath);

            var json = File.ReadAllText(outputJsonPath);
            var obj = JObject.Parse(json);

            return obj["text"]?.ToString() ?? "";
        }
    }
}