using System;
using System.Collections.Generic;
using System.ComponentModel.DataAnnotations;
using System.Linq;
using System.Web;

namespace interfaz_tfg.Models
{
    public class Paciente
    {
        public int PacienteId { get; set; }

        [Required, MaxLength(50)]
        public string CodigoPseudo { get; set; }
    }
}