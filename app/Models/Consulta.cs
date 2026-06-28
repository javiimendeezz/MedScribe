using System;
using System.ComponentModel.DataAnnotations;

namespace interfaz_tfg.Models
{
    public class Consulta
    {
        public int ConsultaId { get; set; }

        public int MedicoId { get; set; }
        public int PacienteId { get; set; }

        public DateTime FechaHoraInicio { get; set; }

        // Opcionales (BD permite NULL)
        public string TranscripcionDiarizadaJson { get; set; }

        [MaxLength(100)]
        public string PipelineVersion { get; set; }

        // ✅ Audio en BD (VARBINARY(MAX))
        public byte[] AudioConsulta { get; set; }
        public byte[] AudioDescripcion { get; set; }
        public byte[] AudioExploracionFisica { get; set; }
        public byte[] AudioPlan { get; set; }

        // ✅ Formato del audio (ej: audio/webm;codecs=opus)
        [MaxLength(100)]
        public string AudioFormat { get; set; }
    }
}
