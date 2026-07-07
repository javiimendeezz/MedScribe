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
using System.Text;
using System.Threading.Tasks;
using Newtonsoft.Json.Linq;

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

        [HttpGet]
        public ActionResult ComplementaryInfo(int id)
        {
            var vm = new ComplementaryInfoViewModel
            {
                ConsultaId = id
            };

            return View(vm);
        }

        [HttpPost]
        [ValidateInput(false)]
        public ActionResult ComplementaryInfo(ComplementaryInfoViewModel model)
        {
            using (var db = new AppDbContext())
            {
                var consulta = db.Consultas.FirstOrDefault(c => c.ConsultaId == model.ConsultaId);
                if (consulta == null)
                    return HttpNotFound("Consulta no encontrada.");

                var informe = db.Informes.FirstOrDefault(i => i.ConsultaId == model.ConsultaId && !i.IsFinal);

                if (informe == null)
                {
                    informe = new Informe
                    {
                        ConsultaId = model.ConsultaId,
                        VersionNum = 1,
                        IsFinal = false,
                        CreatedAt = DateTime.Now,
                        CreatedByMedicoId = consulta.MedicoId,
                        FullText = "",
                        Descripcion = "",
                        ExploracionFisica = "",
                        Medicacion = "",
                        Plan = ""
                    };

                    db.Informes.Add(informe);
                }

                informe.Analitica = model.Analitica;
                informe.OtrasExploraciones = model.OtrasExploraciones;
                informe.OtrasValoraciones = model.OtrasValoraciones;

                if (model.ArchivoTexto != null && model.ArchivoTexto.ContentLength > 0)
                {
                    using (var reader = new StreamReader(model.ArchivoTexto.InputStream, Encoding.UTF8))
                    {
                        var contenidoArchivo = reader.ReadToEnd();

                        informe.OtrasValoraciones =
                            (informe.OtrasValoraciones ?? "") +
                            "\n\n--- Archivo adjunto ---\n" +
                            contenidoArchivo;
                    }
                }

                if (!string.IsNullOrWhiteSpace(model.TextoLibre))
                {
                    informe.OtrasValoraciones =
                        (informe.OtrasValoraciones ?? "") +
                        "\n\n--- Texto libre ---\n" +
                        model.TextoLibre;
                }

                db.SaveChanges();

                return RedirectToAction("AssignSpeakers", "Consulta", new { id = model.ConsultaId });
            }
        }

        [HttpPost]
        public ActionResult SaveSpeakerRoles(SpeakerAssignmentViewModel model)
        {
            var pacienteSpeaker = model.Speakers
                .FirstOrDefault(s => s.AssignedRole == "PACIENTE")
                ?.SpeakerLabel;

            if (string.IsNullOrWhiteSpace(pacienteSpeaker))
            {
                TempData["Error"] = "Debe seleccionar un locutor como Paciente.";
                return RedirectToAction("AssignSpeakers", new { id = model.ConsultaId });
            }

            using (var db = new AppDbContext())
            {
                var consulta = db.Consultas.FirstOrDefault(c => c.ConsultaId == model.ConsultaId);

                if (consulta == null)
                    return HttpNotFound("Consulta no encontrada.");

                var informe = db.Informes
                    .FirstOrDefault(i => i.ConsultaId == model.ConsultaId && !i.IsFinal);

                if (informe == null)
                {
                    informe = new Informe
                    {
                        ConsultaId = model.ConsultaId,
                        VersionNum = 1,
                        IsFinal = false,
                        CreatedAt = DateTime.Now,
                        CreatedByMedicoId = consulta.MedicoId,

                        FullText = "",
                        Descripcion = "",
                        ExploracionFisica = "",
                        Medicacion = "",
                        Toxicologia = "",
                        OtrasExploraciones = "",
                        OtrasValoraciones = "",
                        Analitica = "",
                        Plan = "",

                        ResumenAutomatico = "Resumen automático en curso..."
                    };

                    db.Informes.Add(informe);
                    db.SaveChanges();
                }
                else
                {
                    informe.ResumenAutomatico = "Resumen automático en curso...";
                    db.SaveChanges();
                }
            }

            var consultaId = model.ConsultaId;

            Task.Run(() =>
            {
                try
                {
                    var summaryService = new interfaz_tfg.Services.PythonSummaryService();

                    var summaryJsonPath = summaryService.RunSummaryPipeline(
                        consultaId,
                        pacienteSpeaker
                    );

                    var summaryJson = System.IO.File.ReadAllText(summaryJsonPath);
                    var summaryObj = JObject.Parse(summaryJson);

                    var interventions = summaryObj["interventions"]
                        .Where(i => i["selected"] != null && i["selected"].Value<bool>())
                        .OrderBy(i => i["start"].Value<double>())
                        .Select(i => "• " + i["text"].ToString());

                    var resumen = string.Join(Environment.NewLine, interventions);

                    if (string.IsNullOrWhiteSpace(resumen))
                        resumen = "No se ha podido generar un resumen automático.";

                    using (var db = new AppDbContext())
                    {
                        var informe = db.Informes
                            .FirstOrDefault(i => i.ConsultaId == consultaId && !i.IsFinal);

                        if (informe != null)
                        {
                            informe.ResumenAutomatico = resumen;
                            db.SaveChanges();
                        }
                    }
                }
                catch (Exception ex)
                {
                    using (var db = new AppDbContext())
                    {
                        var informe = db.Informes
                            .FirstOrDefault(i => i.ConsultaId == consultaId && !i.IsFinal);

                        if (informe != null)
                        {
                            informe.ResumenAutomatico =
                                "Error generando resumen automático.\n\n" + ex.Message;

                            db.SaveChanges();
                        }
                    }
                }
            });

            TempData["Message"] = "Roles de locutor guardados correctamente.";

            return RedirectToAction("EditInforme", "Consulta", new { id = model.ConsultaId });
        }

        [HttpGet]
        public ActionResult EditInforme(int id)
        {
            using (var db = new AppDbContext())
            {
                var consulta = db.Consultas.FirstOrDefault(c => c.ConsultaId == id);
                if (consulta == null)
                    return HttpNotFound("Consulta no encontrada.");

                var informe = db.Informes.FirstOrDefault(i => i.ConsultaId == id && !i.IsFinal);

                if (informe == null)
                {
                    informe = new Informe
                    {
                        ConsultaId = id,
                        VersionNum = 1,
                        IsFinal = false,
                        CreatedAt = DateTime.Now,
                        CreatedByMedicoId = consulta.MedicoId,
                        FullText = "",
                        Descripcion = "",
                        ExploracionFisica = "",
                        Medicacion = "",
                        Toxicologia = "",
                        Plan = "",
                        ResumenAutomatico = "Resumen automático pendiente de generación."
                    };

                    db.Informes.Add(informe);
                    db.SaveChanges();
                }

                return View(informe);
            }
        }

        [HttpGet]
        public ActionResult GetInformeStatus(int id)
        {
            using (var db = new AppDbContext())
            {
                var informe = db.Informes
                    .FirstOrDefault(i => i.ConsultaId == id && !i.IsFinal);

                if (informe == null)
                {
                    return Json(
                        new { status = "missing" },
                        JsonRequestBehavior.AllowGet
                    );
                }

                var resumen = informe.ResumenAutomatico ?? "";

                var hasResumen =
                    !string.IsNullOrWhiteSpace(resumen)
                    && !resumen.Contains("pendiente")
                    && !resumen.Contains("en curso")
                    && !resumen.StartsWith("Error generando");

                return Json(new
                {
                    status = "ok",
                    resumen = resumen,
                    hasResumen = hasResumen
                }, JsonRequestBehavior.AllowGet);
            }
        }

        [HttpGet]
        public ActionResult PreviewInforme(int id)
        {
            using (var db = new AppDbContext())
            {
                var informe = db.Informes
                    .FirstOrDefault(i => i.ConsultaId == id && !i.IsFinal);

                if (informe == null)
                    return HttpNotFound("Informe no encontrado.");

                return View(informe);
            }
        }

        [HttpPost]
        [ValidateInput(false)]
        public ActionResult SaveAndPreviewInforme(Informe model)
        {
            using (var db = new AppDbContext())
            {
                var informe = db.Informes
                    .FirstOrDefault(i => i.InformeId == model.InformeId);

                if (informe == null)
                    return HttpNotFound("Informe no encontrado.");

                // Actualizar todos los campos editables

                informe.ResumenAutomatico = model.ResumenAutomatico ?? "";

                informe.Descripcion = model.Descripcion ?? "";
                informe.ExploracionFisica = model.ExploracionFisica ?? "";
                informe.Medicacion = model.Medicacion ?? "";
                informe.Toxicologia = model.Toxicologia ?? "";

                informe.Analitica = model.Analitica ?? "";
                informe.OtrasExploraciones = model.OtrasExploraciones ?? "";
                informe.OtrasValoraciones = model.OtrasValoraciones ?? "";

                informe.Plan = model.Plan ?? "";

                // Generar el texto completo del informe

                informe.FullText =
                    "RESUMEN AUTOMÁTICO\r\n" +
                    informe.ResumenAutomatico +

                    "\r\n\r\nDESCRIPCIÓN / MOTIVO DE CONSULTA\r\n" +
                    informe.Descripcion +

                    "\r\n\r\nEXPLORACIÓN FÍSICA\r\n" +
                    informe.ExploracionFisica +

                    "\r\n\r\nMEDICACIÓN\r\n" +
                    informe.Medicacion +

                    "\r\n\r\nTOXICOLOGÍA\r\n" +
                    informe.Toxicologia +

                    "\r\n\r\nANALÍTICA\r\n" +
                    informe.Analitica +

                    "\r\n\r\nOTRAS EXPLORACIONES\r\n" +
                    informe.OtrasExploraciones +

                    "\r\n\r\nOTRAS VALORACIONES\r\n" +
                    informe.OtrasValoraciones +

                    "\r\n\r\nPLAN TERAPÉUTICO\r\n" +
                    informe.Plan;

                db.SaveChanges();

                return RedirectToAction(
                    "PreviewInforme",
                    "Consulta",
                    new { id = informe.ConsultaId }
                );
            }
        }

        [HttpPost]
        [ValidateInput(false)]
        public ActionResult FinalizeInforme(int informeId)
        {
            using (var db = new AppDbContext())
            {
                var informe = db.Informes.FirstOrDefault(i => i.InformeId == informeId);

                if (informe == null)
                    return HttpNotFound("Informe no encontrado.");

                informe.Descripcion = informe.Descripcion ?? "";
                informe.ExploracionFisica = informe.ExploracionFisica ?? "";
                informe.Plan = informe.Plan ?? "";
                informe.Medicacion = informe.Medicacion ?? "";
                informe.Toxicologia = informe.Toxicologia ?? "";
                informe.ResumenAutomatico = informe.ResumenAutomatico ?? "";
                informe.Analitica = informe.Analitica ?? "";
                informe.OtrasExploraciones = informe.OtrasExploraciones ?? "";
                informe.OtrasValoraciones = informe.OtrasValoraciones ?? "";

                informe.FullText =
                    "RESUMEN AUTOMÁTICO\n" + informe.ResumenAutomatico + "\n\n" +
                    "DESCRIPCIÓN / MOTIVO DE CONSULTA\n" + informe.Descripcion + "\n\n" +
                    "EXPLORACIÓN FÍSICA\n" + informe.ExploracionFisica + "\n\n" +
                    "ANALÍTICA\n" + informe.Analitica + "\n\n" +
                    "OTRAS EXPLORACIONES\n" + informe.OtrasExploraciones + "\n\n" +
                    "OTRAS VALORACIONES\n" + informe.OtrasValoraciones + "\n\n" +
                    "MEDICACIÓN\n" + informe.Medicacion + "\n\n" +
                    "TOXICOLOGÍA\n" + informe.Toxicologia + "\n\n" +
                    "PLAN\n" + informe.Plan;

                informe.IsFinal = true;

                db.SaveChanges();

                TempData["Message"] = "Informe finalizado correctamente.";

                return RedirectToAction("Start", "Consulta");
            }
        }



        [HttpPost]
        [ValidateInput(false)]
        public ActionResult SaveInformeDraft(Informe model)
        {
            using (var db = new AppDbContext())
            {
                var informe = db.Informes.FirstOrDefault(i => i.InformeId == model.InformeId);
                if (informe == null)
                    return HttpNotFound("Informe no encontrado.");

                informe.ResumenAutomatico = model.ResumenAutomatico ?? "";
                informe.Descripcion = model.Descripcion ?? "";
                informe.ExploracionFisica = model.ExploracionFisica ?? "";
                informe.Medicacion = model.Medicacion;
                informe.Toxicologia = model.Toxicologia;
                informe.Plan = model.Plan ?? "";
                informe.Analitica = model.Analitica;
                informe.OtrasExploraciones = model.OtrasExploraciones;
                informe.OtrasValoraciones = model.OtrasValoraciones;

                informe.FullText =
                    "RESUMEN AUTOMÁTICO\n" + (informe.ResumenAutomatico ?? "") + "\n\n" +
                    "DESCRIPCIÓN / MOTIVO DE CONSULTA\n" + (informe.Descripcion ?? "") + "\n\n" +
                    "EXPLORACIÓN FÍSICA\n" + (informe.ExploracionFisica ?? "") + "\n\n" +
                    "ANALÍTICA\n" + (informe.Analitica ?? "") + "\n\n" +
                    "OTRAS VALORACIONES\n" + (informe.OtrasValoraciones ?? "") + "\n\n" +
                    "MEDICACIÓN\n" + (informe.Medicacion ?? "") + "\n\n" +
                    "TOXICOLOGÍA\n" + (informe.Toxicologia ?? "") + "\n\n" +
                    "PLAN\n" + (informe.Plan ?? "");

                db.SaveChanges();

                return RedirectToAction("EditInforme", "Consulta", new { id = informe.ConsultaId });
            }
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
                {
                    ViewBag.ConsultaId = id;
                    return View("PipelinePending");
                }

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

            using (var db = new AppDbContext())
            {
                var consulta = db.Consultas.FirstOrDefault(c => c.ConsultaId == consultaId);
                if (consulta == null)
                    return new HttpStatusCodeResult(404, "Consulta no existe.");

                consulta.AudioConsulta = bytes;
                consulta.AudioFormat = format;
                consulta.TranscripcionDiarizadaJson = null;
                consulta.PipelineVersion = "0.3.0_running";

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
            }

            Task.Run(() =>
            {
                try
                {
                    var pipeline = new interfaz_tfg.Services.PythonPipelineService();
                    var resultJsonPath = pipeline.RunPreprocessPipeline(consultaId, tempAudioPath);
                    var json = System.IO.File.ReadAllText(resultJsonPath);

                    using (var db = new AppDbContext())
                    {
                        var consulta = db.Consultas.FirstOrDefault(c => c.ConsultaId == consultaId);
                        if (consulta == null) return;

                        consulta.TranscripcionDiarizadaJson = json;
                        consulta.PipelineVersion = "0.3.0_done";

                        db.SaveChanges();
                    }
                }
                catch (Exception ex)
                {
                    using (var db = new AppDbContext())
                    {
                        var consulta = db.Consultas.FirstOrDefault(c => c.ConsultaId == consultaId);
                        if (consulta == null) return;

                        consulta.TranscripcionDiarizadaJson =
                            "{ \"status\": \"error\", \"message\": " +
                            Newtonsoft.Json.JsonConvert.ToString(ex.Message) +
                            " }";

                        consulta.PipelineVersion = "0.3.0_error";

                        db.SaveChanges();
                    }
                }
            });

            return Json(new
            {
                tempAudioPath = tempAudioPath,
                redirectUrl = Url.Action("ComplementaryInfo", "Consulta", new { id = consultaId })
            });
        }

        [HttpPost]
        public ActionResult TranscribeInformeField(int consultaId, string fieldName, HttpPostedFileBase audio)
        {
            if (audio == null || audio.ContentLength == 0)
                return new HttpStatusCodeResult(400, "Audio vacío.");

            if (string.IsNullOrWhiteSpace(fieldName))
                return new HttpStatusCodeResult(400, "Campo no indicado.");

            var allowedFields = new[]
            {
        "Descripcion",
        "ExploracionFisica",
        "Medicacion",
        "Toxicologia",
        "Plan"
    };

            if (!allowedFields.Contains(fieldName))
                return new HttpStatusCodeResult(400, "Campo no permitido.");

            var tempFolder = Path.Combine(
                Path.GetTempPath(),
                "TFG_Oncologia",
                "consultas",
                consultaId.ToString(),
                "dictation",
                fieldName
            );

            Directory.CreateDirectory(tempFolder);

            var extension = GetAudioExtension(audio.ContentType);
            var audioPath = Path.Combine(tempFolder, "dictado" + extension);

            audio.SaveAs(audioPath);

            try
            {
                var service = new interfaz_tfg.Services.PythonFieldTranscriptionService();

                var text = service.TranscribeFieldAudio(
                    consultaId,
                    fieldName,
                    audioPath
                );

                return Json(new
                {
                    status = "ok",
                    fieldName = fieldName,
                    text = text
                });
            }
            catch (Exception ex)
            {
                return Json(new
                {
                    status = "error",
                    message = ex.Message
                });
            }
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