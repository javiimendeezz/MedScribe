# MedScribe

## Sistema inteligente de apoyo a la elaboración de informes clínicos

Trabajo Fin de Grado

Universidad de Málaga

Autor: Javier Méndez Parrilla

---

# Objetivo

MedScribe constituye una prueba de concepto de un sistema capaz de asistir al profesional sanitario durante la elaboración de informes clínicos.

La aplicación integra tecnologías web, procesamiento de audio e Inteligencia Artificial para registrar una consulta médica, procesarla automáticamente y facilitar la generación de un informe clínico editable que será finalmente validado por el profesional sanitario.

La aplicación se desarrolla mediante ASP.NET MVC y emplea un pipeline de procesamiento implementado en Python basado en WhisperX.

---

# Tecnologías utilizadas

- ASP.NET MVC 5
- Entity Framework 6
- SQL Server
- Python 3.12
- WhisperX
- Pyannote Audio
- FFmpeg
- Bootstrap
- JavaScript

---

# Estado actual

Actualmente el sistema implementa un flujo completo de generación asistida de informes clínicos:

- registro de la consulta;
- grabación de audio desde el navegador;
- almacenamiento permanente en SQL Server;
- transcripción automática;
- alineación temporal;
- diarización automática;
- identificación manual de locutores;
- incorporación de información clínica complementaria;
- generación automática de un resumen clínico;
- edición asistida del informe;
- dictado por voz de campos individuales;
- revisión final;
- validación del informe.

---

# Arquitectura

```
Navegador
      │
      ▼
ASP.NET MVC
      │
      ▼
SQL Server
      │
      ▼
PythonPipelineService
      │
      ▼
FFmpeg
      │
      ▼
WhisperX
      │
      ├── Transcripción
      ├── Alineación
      └── Diarización
      │
      ▼
Resumen extractivo
      │
      ▼
Edición del informe
      │
      ▼
Versión final
```

---

# Flujo de funcionamiento

```
Inicio consulta
      │
      ▼
Grabación
      │
      ▼
Pipeline IA
      │
      ▼
Asignación de locutores
      │
      ▼
Información clínica complementaria
      │
      ▼
Resumen automático
      │
      ▼
Edición asistida
      │
      ▼
Vista previa
      │
      ▼
Versión final
```

---

# Organización del repositorio

```
Trabajo Fin de Grado/
│
├── app/
│   ├── Controllers/
│   ├── Models/
│   ├── Services/
│   ├── Views/
│   ├── PythonScripts/
│   └── Content/
│
├── database/
│   └── schema.sql
│
├── experiments/
│
├── requirements.txt
├── requirements-lock.txt
├── README.md
├── README_EJECUCION.md
└── iniciar_medscribe.bat
```

---

# Características implementadas

## Consulta

- Registro automático.
- Grabación desde navegador.
- VU-meter en tiempo real.
- Almacenamiento SQL Server.

## Pipeline

- Conversión mediante FFmpeg.
- WhisperX.
- Alineación temporal.
- Diarización.

## Informe

- Resumen automático.
- Edición manual.
- Dictado mediante WhisperX.
- Información complementaria.
- Vista previa.
- Validación final.

---

# Estado del proyecto

El proyecto constituye una prueba de concepto completamente funcional que integra tecnologías web e Inteligencia Artificial para asistir en la elaboración de informes clínicos, manteniendo siempre al profesional sanitario como responsable final del documento generado.