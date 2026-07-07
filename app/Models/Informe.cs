using System;
using System.Collections.Generic;
using System.Linq;
using System.Web;

namespace interfaz_tfg.Models
{
    public class Informe
    {
        public int InformeId { get; set; }
        public int ConsultaId { get; set; }

        public int VersionNum { get; set; }
        public bool IsFinal { get; set; }
        public DateTime CreatedAt { get; set; }

        public int CreatedByMedicoId { get; set; }

        public string FullText { get; set; }

        // Dejo campos del esquema como string (opcionales)
        public string Descripcion { get; set; }
        public string ExploracionFisica { get; set; }
        public string Medicacion { get; set; }
        public string Toxicologia { get; set; }
        public string OtrasExploraciones { get; set; }
        public string OtrasValoraciones { get; set; }
        public string Analitica { get; set; }
        public string Plan { get; set; }

        public string ResumenAutomatico { get; set; }
    }
}