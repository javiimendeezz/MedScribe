using System.Linq;
using System.Web.Mvc;
using interfaz_tfg.Data;
using interfaz_tfg.Models;


namespace interfaz_tfg.Controllers
{
    public class TestDbController : Controller
    {
        public ActionResult Index()
        {
            using (var db = new AppDbContext())
            {
                var dbName = db.Database.Connection.Database;
                var server = db.Database.Connection.DataSource;

                var medicos = db.Medicos.Count();
                var pacientes = db.Pacientes.Count();

                return Content($"OK. Server={server}, DB={dbName}. Medicos={medicos}, Pacientes={pacientes}");
            }
        }

        public ActionResult Seed()
        {
            using (var db = new AppDbContext())
            {
                db.Medicos.Add(new Models.Medico { Nombre = "MED_WEB_11" });
                db.Pacientes.Add(new Models.Paciente { CodigoPseudo = "PAC_WEB_11" });
                db.SaveChanges();
            }

            return RedirectToAction("Index");
        }

        public ActionResult Cleanup()
        {
            using (var db = new AppDbContext())
            {
                var m = db.Medicos.Where(x => x.Nombre == "MED_WEB_1").ToList();
                var p = db.Pacientes.Where(x => x.CodigoPseudo == "PAC_WEB_1").ToList();
                var m2 = db.Medicos.Where(x => x.Nombre == "MED_WEB_11").ToList();
                var p2 = db.Pacientes.Where(x => x.CodigoPseudo == "PAC_WEB_11").ToList(); 

                db.Medicos.RemoveRange(m);
                db.Pacientes.RemoveRange(p);
                db.Medicos.RemoveRange(m2);
                db.Pacientes.RemoveRange(p2);

                db.SaveChanges();
            }

            return RedirectToAction("Index");
        }

    }
}
