# Aplicación web (ASP.NET MVC)

## Objetivo

La aplicación constituye una prueba de concepto de un asistente clínico capaz de registrar una consulta médica, procesar automáticamente el audio mediante técnicas de Inteligencia Artificial y asistir al médico en la elaboración del informe clínico.

La aplicación se desarrolla en ASP.NET MVC siguiendo una arquitectura cliente-servidor y actuará como interfaz de usuario del pipeline desarrollado en Python.

---

## Estado actual

Actualmente la aplicación implementa el flujo inicial de captura y almacenamiento de consultas.

### Inicio de consulta

La pantalla inicial permite introducir un identificador de médico y paciente (actualmente sin validación contra la base de datos) y crear una nueva consulta.

Tras ello se obtiene un identificador único de consulta que servirá para asociar todos los datos generados durante el procesamiento.

---

### Grabación de audio

La consulta puede grabarse directamente desde el navegador utilizando la API MediaRecorder.

Características actuales:

- solicitud automática de permisos de acceso al micrófono;
- indicador visual del nivel de entrada del micrófono;
- confirmación de inicio y finalización de la grabación;
- grabación en formato comprimido WebM/Opus.

La utilización de WebM permite reducir significativamente el tamaño del audio respecto al almacenamiento PCM/WAV empleado durante las primeras versiones del proyecto, facilitando el almacenamiento de consultas largas.

---

### Almacenamiento

Al finalizar la grabación, el audio se almacena simultáneamente en dos ubicaciones:

- **Base de datos SQL Server**, como almacenamiento permanente de la consulta.
- **Carpeta temporal de procesamiento**, donde el archivo queda preparado para ser procesado por el pipeline de IA.

Actualmente el flujo implementado es:

```
Inicio consulta
      ↓
Grabación navegador
      ↓
Audio WebM
      ↓
Base de datos
      ↓
Archivo temporal
      ↓
Pantalla PostConsulta
```

---

### Base de datos

Actualmente se almacena:

- identificador de consulta;
- fecha y hora de creación;
- audio de la consulta;
- formato MIME del audio.

Esta información constituye el punto de partida para el procesamiento posterior.

---

## Próximas fases

Las siguientes funcionalidades se integrarán progresivamente sobre la infraestructura ya implementada:

1. Conversión temporal del audio mediante FFmpeg.
2. Transcripción automática mediante WhisperX.
3. Diarización de locutores.
4. Resumen extractivo del paciente.
5. Visualización y edición del informe clínico.
6. Almacenamiento de resultados en la base de datos.
7. Exportación del informe final.

---

## Arquitectura prevista

```
Navegador
      │
      ▼
ASP.NET MVC
      │
      ▼
Base de datos SQL Server
      │
      ▼
Audio temporal (.webm)
      │
      ▼
Pipeline Python
    ├── FFmpeg
    ├── WhisperX
    ├── Diarización
    └── Resumen extractivo
      │
      ▼
Resultados
      │
      ▼
Informe clínico editable
```


## Decisiones de diseño

Durante el desarrollo se adoptaron las siguientes decisiones arquitectónicas:

- utilización de ASP.NET MVC como aplicación cliente-servidor;
- desarrollo del pipeline de IA como componente independiente en Python;
- comunicación entre ambos mediante archivos temporales y resultados estructurados en JSON;
- almacenamiento permanente del audio en base de datos;
- utilización de archivos temporales únicamente durante el procesamiento;
- grabación en formato WebM/Opus para minimizar el tamaño de almacenamiento y facilitar consultas de larga duración.