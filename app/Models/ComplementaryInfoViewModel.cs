using System.Web;

namespace interfaz_tfg.Models
{
    public class ComplementaryInfoViewModel
    {
        public int ConsultaId { get; set; }

        public string Analitica { get; set; }
        public string OtrasExploraciones { get; set; }
        public string OtrasValoraciones { get; set; }

        public string TextoLibre { get; set; }

        public HttpPostedFileBase ArchivoTexto { get; set; }
    }
}