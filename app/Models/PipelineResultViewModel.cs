using System.Collections.Generic;

namespace interfaz_tfg.Models
{
    public class PipelineResultViewModel
    {
        public string status { get; set; }
        public List<PipelineSegmentViewModel> segments { get; set; }
    }

    public class PipelineSegmentViewModel
    {
        public string speaker { get; set; }
        public double start { get; set; }
        public double end { get; set; }
        public string text { get; set; }
    }
}