using interfaz_tfg.Data;
using interfaz_tfg.Models;
using System;
using System.Configuration;
using System.Linq;
using System.Web.Mvc;
using System.IO;
using System.Web;
using System.Collections.Generic;
using Newtonsoft.Json;

namespace interfaz_tfg.Controllers
{
    public class ConsultaController : Controller
    {
        [HttpGet]
        public ActionResult Start()
        {
            return View();
        }

        [HttpPost]
        public ActionResult CreateConsulta(string MedicoPseudo, string PacientePseudo)
        {
            if (string.IsNullOrWhiteSpace(MedicoPseudo) || string.IsNullOrWhiteSpace(PacientePseudo))
                return new HttpStatusCodeResult(400, "Pseudónimos obligatorios.");

            MedicoPseudo = MedicoPseudo.Trim();
            PacientePseudo = PacientePseudo.Trim();

            using (var db = new AppDbContext())
            {
                var medico = db.Medicos.FirstOrDefault(m => m.Nombre == MedicoPseudo);
                if (medico == null)
                {
                    medico = new Medico { Nombre = MedicoPseudo };
                    db.Medicos.Add(medico);
                    db.SaveChanges();
                }

                var paciente = db.Pacientes.FirstOrDefault(p => p.CodigoPseudo == PacientePseudo);
                if (paciente == null)
                {
                    paciente = new Paciente { CodigoPseudo = PacientePseudo };
                    db.Pacientes.Add(paciente);
                    db.SaveChanges();
                }

                var consulta = new Consulta
                {
                    MedicoId = medico.MedicoId,
                    PacienteId = paciente.PacienteId,
                    FechaHoraInicio = DateTime.Now,
                    TranscripcionDiarizadaJson = null,
                    PipelineVersion = null
                };

                db.Consultas.Add(consulta);
                db.SaveChanges();

                return Json(new { consultaId = consulta.ConsultaId });
            }
        }

        [HttpPost]
        public ActionResult SaveSpeakerRoles(SpeakerAssignmentViewModel model)
        {
            // Temporalmente solo validamos que llega el formulario.
            // Más adelante guardaremos roles en BBDD y lanzaremos el resumen.

            TempData["Message"] = "Roles de locutor guardados correctamente.";

            return RedirectToAction("PostConsulta", new { id = model.ConsultaId });
        }

        [HttpGet]
        public ActionResult DownloadConsultaAudio(int id)
        {
            using (var db = new AppDbContext())
            {
                var consulta = db.Consultas.FirstOrDefault(c => c.ConsultaId == id);
                if (consulta == null) return HttpNotFound();

                if (consulta.AudioConsulta == null || consulta.AudioConsulta.Length == 0)
                    return new HttpStatusCodeResult(404, "No hay audio.");

                var contentType = string.IsNullOrWhiteSpace(consulta.AudioFormat)
                    ? "application/octet-stream"
                    : consulta.AudioFormat;

                // Extensión por comodidad (no estrictamente necesaria)
                var ext = contentType.Contains("ogg") ? "ogg" : "webm";
                var fileName = $"consulta_{id}.{ext}";

                return File(consulta.AudioConsulta, contentType, fileName);
            }
        }
        [HttpGet]
        public ActionResult AssignSpeakers(int id)
        {
            using (var db = new AppDbContext())
            {
                var consulta = db.Consultas.FirstOrDefault(c => c.ConsultaId == id);
                if (consulta == null)
                    return HttpNotFound("Consulta no encontrada.");

                if (string.IsNullOrWhiteSpace(consulta.TranscripcionDiarizadaJson))
                    return RedirectToAction("PostConsulta", new { id = id });

                var pipelineResult = Newtonsoft.Json.JsonConvert
                    .DeserializeObject<PipelineResultViewModel>(consulta.TranscripcionDiarizadaJson);

                var speakers = pipelineResult.segments
                    .Where(s => !string.IsNullOrWhiteSpace(s.speaker))
                    .GroupBy(s => s.speaker)
                    .Select(g => new SpeakerPreviewViewModel
                    {
                        SpeakerLabel = g.Key,
                        SegmentCount = g.Count(),
                        TotalSeconds = g.Sum(s => s.end - s.start),
                        PreviewTexts = g
                            .Select(s => s.text)
                            .Where(t => !string.IsNullOrWhiteSpace(t))
                            .Take(5)
                            .ToList()
                    })
                    .ToList();

                var vm = new SpeakerAssignmentViewModel
                {
                    ConsultaId = id,
                    Speakers = speakers
                };

                return View(vm);
            }
        }


        [HttpPost]
        public ActionResult UploadConsultaAudio(int consultaId, HttpPostedFileBase audio)
        {
            if (audio == null || audio.ContentLength == 0)
                return new HttpStatusCodeResult(400, "Audio vacío.");

            byte[] bytes;
            using (var ms = new MemoryStream())
            {
                audio.InputStream.CopyTo(ms);
                bytes = ms.ToArray();
            }

            var format = string.IsNullOrWhiteSpace(audio.ContentType)
                ? "application/octet-stream"
                : audio.ContentType;

            string tempAudioPath;
            string resultJsonPath;

            using (var db = new AppDbContext())
            {
                var consulta = db.Consultas.FirstOrDefault(c => c.ConsultaId == consultaId);
                if (consulta == null)
                    return new HttpStatusCodeResult(404, "Consulta no existe.");

                consulta.AudioConsulta = bytes;
                consulta.AudioFormat = format;

                db.SaveChanges();

                var tempFolder = Path.Combine(
                    Path.GetTempPath(),
                    "TFG_Oncologia",
                    "consultas",
                    consulta.ConsultaId.ToString()
                );

                Directory.CreateDirectory(tempFolder);

                var extension = GetAudioExtension(format);
                tempAudioPath = Path.Combine(tempFolder, "consulta" + extension);

                System.IO.File.WriteAllBytes(tempAudioPath, bytes);

                var pipeline = new interfaz_tfg.Services.PythonPipelineService();
                resultJsonPath = pipeline.RunTestPipeline(consulta.ConsultaId, tempAudioPath);
                consulta.TranscripcionDiarizadaJson = System.IO.File.ReadAllText(resultJsonPath);
                consulta.PipelineVersion = "test_pipeline_v1";
                db.SaveChanges();
            }

            return Json(new
            {
                tempAudioPath = tempAudioPath,
                resultJsonPath = resultJsonPath,
                redirectUrl = Url.Action("AssignSpeakers", "Consulta", new { id = consultaId })
            });
        }

       
        private static string GetAudioExtension(string contentType)
        {
            if (string.IsNullOrWhiteSpace(contentType))
                return ".bin";

            contentType = contentType.ToLowerInvariant();

            if (contentType.Contains("wav"))
                return ".wav";

            if (contentType.Contains("webm"))
                return ".webm";

            if (contentType.Contains("ogg"))
                return ".ogg";

            if (contentType.Contains("mpeg") || contentType.Contains("mp3"))
                return ".mp3";

            return ".bin";
        }

        [HttpGet]
        public ActionResult PostConsulta(int id, string speaker = "MEDICO")
        {
            using (var db = new AppDbContext())
            {
                var consulta = db.Consultas.FirstOrDefault(c => c.ConsultaId == id);
                if (consulta == null)
                    return HttpNotFound("Consulta no encontrada.");

                ViewBag.Speaker = speaker;
                return View(consulta);
            }
        }



    }

}