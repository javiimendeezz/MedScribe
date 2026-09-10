# MedScribe

**Aplicación web local para la transcripción de consultas oncológicas y el apoyo a la elaboración de informes clínicos estructurados.**

Trabajo Fin de Grado · Universidad de Málaga  
Autor: Javier Méndez Parrilla

## Descripción

MedScribe es una prueba de concepto que registra una consulta, procesa el audio localmente y facilita la elaboración de un informe clínico editable. Combina una aplicación ASP.NET MVC con un pipeline Python basado en WhisperX.

El profesional mantiene el control del proceso: identifica los locutores, revisa la transcripción y el resumen, edita los apartados del informe y confirma la versión final.

## Funcionalidades

- Registro pseudonimizado de médico y paciente.
- Grabación de audio desde el navegador.
- Almacenamiento del audio y de la consulta en SQL Server.
- Conversión del audio mediante FFmpeg.
- Transcripción local con WhisperX.
- Alineación temporal y diarización con `pyannote.audio`.
- Asignación manual de roles a los locutores.
- Resumen extractivo de las intervenciones del paciente.
- Incorporación de información clínica complementaria.
- Edición estructurada del informe.
- Dictado opcional de campos individuales.
- Previsualización, impresión en PDF y confirmación final.

## Flujo principal

```text
Pseudónimos
    ↓
Grabación de la consulta
    ↓
Información clínica complementaria
    ↓
Transcripción, alineación y diarización
    ↓
Asignación de locutores
    ↓
Resumen extractivo
    ↓
Edición del informe
    ↓
Previsualización
    ↓
Confirmación final
```

## Arquitectura

```text
Navegador
    ↓
ASP.NET MVC 5
    ├── Entity Framework 6
    ├── SQL Server
    └── Servicios de integración con Python
            ↓
          FFmpeg
            ↓
         WhisperX
            ├── Transcripción
            ├── Alineación
            └── Diarización
            ↓
      Resumen extractivo
            ↓
      Informe estructurado
```

Todo el procesamiento principal se ejecuta en el equipo local. La conexión a Internet solo es necesaria durante la instalación y la descarga inicial de los modelos.

## Tecnologías principales

| Componente | Versión utilizada |
|---|---:|
| .NET Framework | 4.7.2 |
| ASP.NET MVC | 5.2.9 |
| Entity Framework | 6.5.1 |
| Python | 3.12.6 |
| WhisperX | 3.3.4 |
| PyTorch / TorchAudio | 2.5.1+cpu |
| CTranslate2 | 4.4.0 |
| pyannote.audio | 3.4.0 |
| FFmpeg | 8.0 |
| Base de datos | SQL Server |

La aplicación se desarrolló con Visual Studio Community 2022 y se probó en Google Chrome y Opera.

## Organización del repositorio

```text
.
├── app/                         # Aplicación ASP.NET MVC
│   ├── Controllers/
│   ├── Data/
│   ├── Models/
│   ├── Services/
│   ├── Views/
│   └── PythonScripts/
├── database/
│   └── schema.sql               # Creación de TFG_Oncologia
├── experiments/                 # Evaluación técnica y figuras
├── requirements.txt             # Dependencias directas
├── requirements-lock.txt        # Entorno Python reproducible
├── iniciar_medscribe.bat        # Inicio con IIS Express
├── README_EJECUCION.md          # Instalación y ejecución
└── LICENSE
```

La memoria académica se mantiene en Overleaf y no forma parte de la estructura de ejecución.

## Inicio rápido

1. Instalar Visual Studio 2022 con soporte para ASP.NET, IIS Express, SQL Server, Python 3.12 y FFmpeg.
2. Ejecutar `database/schema.sql` en SQL Server.
3. Crear el entorno e instalar las dependencias:

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements-lock.txt
```

4. Aceptar las condiciones de los modelos de Pyannote y configurar `HuggingFaceToken` en `app/Web.config`.
5. Compilar `app/interfaz_tfg.sln` al menos una vez.
6. Ejecutar `iniciar_medscribe.bat`.

La aplicación se abre en:

```text
http://localhost:8080/Consulta/Start
```

La instalación completa está documentada en [README_EJECUCION.md](README_EJECUCION.md).

## Base de datos

La conexión predeterminada utiliza autenticación integrada de Windows:

```text
Server=localhost;
Database=TFG_Oncologia;
Trusted_Connection=True;
MultipleActiveResultSets=True;
```

> **Advertencia:** `database/schema.sql` elimina las tablas existentes antes de volver a crearlas. Debe realizarse una copia de seguridad si existen datos que se quieran conservar.

## Entorno experimental

La carpeta [`experiments/`](experiments/) contiene la evaluación de:

- nueve configuraciones ASR basadas en WhisperX, Vosk, whisper.cpp, Nemotron y Qwen3-ASR;
- calidad y posicionamiento del micrófono;
- diarización y sensibilidad al collar temporal;
- métodos de resumen extractivo;
- influencia de los parámetros `alpha` y `top_k`.

Nemotron y Qwen3-ASR utilizan entornos virtuales independientes y no son necesarios para ejecutar la aplicación principal. Los detalles se encuentran en [`experiments/README.md`](experiments/README.md).

## Privacidad y alcance

MedScribe está diseñado para demostrar un procesamiento local, pero sigue siendo un prototipo académico:

- no incorpora autenticación de usuarios;
- debe utilizar pseudónimos y datos de prueba;
- no es un producto sanitario;
- la transcripción y el resumen pueden contener errores;
- el informe debe revisarse y validarse siempre por un profesional.

No debe utilizarse con información clínica real sin una evaluación previa de seguridad, privacidad, despliegue y cumplimiento normativo.

## Estado

El flujo principal está implementado de extremo a extremo y permite pasar desde la grabación de una consulta hasta la confirmación de un informe clínico editable.

## Licencia

Consulte el archivo [LICENSE](LICENSE).
