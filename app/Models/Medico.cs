using System;
using System.Collections.Generic;
using System.ComponentModel.DataAnnotations;
using System.Linq;
using System.Web;

namespace interfaz_tfg.Models
{
    public class Medico
    {
        public int MedicoId { get; set; }

        [Required, MaxLength(200)]
        public string Nombre { get; set; }
    }
}