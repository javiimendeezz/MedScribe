using System.Collections.Generic;

namespace interfaz_tfg.Models
{
    public class SpeakerAssignmentViewModel
    {
        public int ConsultaId { get; set; }
        public string AssignedRole { get; set; }
        public List<SpeakerPreviewViewModel> Speakers { get; set; } = new List<SpeakerPreviewViewModel>();
    }

    public class SpeakerPreviewViewModel
    {
        public string SpeakerLabel { get; set; }
        public int SegmentCount { get; set; }
        public double TotalSeconds { get; set; }
        public string AssignedRole { get; set; }
        public List<string> PreviewTexts { get; set; } = new List<string>();
    }
}