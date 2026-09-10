# Instalación y ejecución local de MedScribe

Esta guía prepara la aplicación principal. Nemotron y Qwen3-ASR pertenecen al entorno experimental y no son necesarios para ejecutar MedScribe.

## 1. Requisitos

- Windows 10 o posterior, de 64 bits.
- Visual Studio Community 2022 o edición compatible.
- Carga de trabajo **Desarrollo de ASP.NET y web**.
- .NET Framework 4.7.2 y su paquete de destino.
- IIS Express.
- SQL Server o SQL Server Express.
- Python 3.12.
- FFmpeg disponible en `PATH`.
- Conexión a Internet durante la descarga inicial de modelos.
- Google Chrome u Opera.

Entorno utilizado durante el desarrollo:

```text
Visual Studio Community 2022 17.8
Python 3.12.6
WhisperX 3.3.4
torch 2.5.1+cpu
torchaudio 2.5.1+cpu
CTranslate2 4.4.0
pyannote.audio 3.4.0
FFmpeg 8.0
```

## 2. Preparar SQL Server

Ejecute:

```text
database/schema.sql
```

El script crea `TFG_Oncologia` si no existe, elimina las tablas anteriores y vuelve a generar el esquema completo.

> **Advertencia:** la ejecución elimina los datos existentes. Realice una copia de seguridad antes de usar el script sobre una instalación que quiera conservar.

La conexión predeterminada está en `app/Web.config`:

```xml
<add name="TFG_Oncologia"
     connectionString="Server=localhost;Database=TFG_Oncologia;Trusted_Connection=True;MultipleActiveResultSets=True;"
     providerName="System.Data.SqlClient" />
```

Se utiliza autenticación integrada de Windows. Para una instancia SQL Express con nombre, adapte `Server`, por ejemplo:

```text
Server=localhost\SQLEXPRESS;
```

## 3. Crear el entorno Python

Desde la raíz:

```bash
python -m venv .venv
```

Activación en Git Bash:

```bash
source .venv/Scripts/activate
```

Activación en CMD:

```bat
.venv\Scripts\activate
```

Instalación recomendada:

```bash
python -m pip install --upgrade pip
pip install -r requirements-lock.txt
```

Instalación simplificada:

```bash
pip install -r requirements.txt
```

Comprobación:

```bash
python -c "from importlib.metadata import version; import torch; print('WhisperX:', version('whisperx')); print('Torch:', torch.__version__); print('Pyannote:', version('pyannote.audio'))"
```

La carpeta `.venv` debe permanecer en la raíz. Los servicios C# localizan Python mediante:

```text
.venv\Scripts\python.exe
```

## 4. Instalar FFmpeg

Instale FFmpeg y añada su carpeta `bin` a `PATH`.

Compruebe la instalación:

```bash
ffmpeg -version
```

## 5. Configurar Hugging Face

1. Cree una cuenta en Hugging Face.
2. Genere un token de lectura.
3. Acepte las condiciones de:
   - `pyannote/speaker-diarization-3.1`
   - `pyannote/segmentation-3.0`
4. Abra `app/Web.config`.
5. Configure:

```xml
<add key="HuggingFaceToken"
     value="AQUI_TU_TOKEN_DE_HUGGINGFACE" />
```

No publique ni suba el token real al repositorio.

## 6. Restaurar y compilar

Abra:

```text
app/interfaz_tfg.sln
```

En Visual Studio:

1. restaure los paquetes NuGet;
2. seleccione una configuración de compilación;
3. compile la solución.

## 7. Iniciar MedScribe

Desde la raíz:

```bat
iniciar_medscribe.bat
```

El script comprueba IIS Express y `app/Web.config`, sirve la carpeta `app`, utiliza el puerto 8080 y abre el navegador.

URL:

```text
http://localhost:8080/Consulta/Start
```

Para detener la aplicación, cierre la ventana de IIS Express.

## 8. Primera ejecución

La primera consulta puede tardar más porque WhisperX y Pyannote descargan sus modelos.

Los archivos temporales se generan en:

```text
%TEMP%\TFG_Oncologia\consultas
```

El audio original se almacena en SQL Server junto con la consulta.

## 9. Flujo de uso

1. Introducir el pseudónimo del médico y del paciente.
2. Pulsar **Iniciar consulta**.
3. Grabar la conversación.
4. Pulsar **Finalizar consulta**.
5. Pulsar **Subir y continuar**.
6. Añadir información clínica complementaria.
7. Esperar al procesamiento.
8. Asignar los roles de los locutores.
9. Pulsar **Confirmar locutores y generar resumen**.
10. Revisar el resumen y editar el informe.
11. Utilizar el dictado opcional.
12. Pulsar **Previsualizar informe final**.
13. Volver a editar, imprimir en PDF o confirmar la versión final.

## 10. Comprobación rápida

La instalación es correcta cuando:

- `ffmpeg -version` funciona;
- el entorno permite importar WhisperX y PyTorch;
- SQL Server contiene `TFG_Oncologia`;
- IIS Express se inicia;
- `/Consulta/Start` se abre;
- una grabación puede subirse y procesarse.

## 11. Problemas frecuentes

### IIS Express no encontrado

Compruebe:

```text
C:\Program Files\IIS Express\iisexpress.exe
```

Instale IIS Express o la carga de trabajo web de Visual Studio.

### Error de base de datos

Revise:

- que SQL Server esté iniciado;
- que `TFG_Oncologia` exista;
- que la instancia coincida con `app/Web.config`;
- que el usuario de Windows tenga permisos.

### `ffmpeg` no se reconoce

Añada la carpeta `bin` de FFmpeg a `PATH` y abra una terminal nueva.

### Error de diarización

Revise el token y la aceptación de las condiciones de ambos modelos de Pyannote.

### No se encuentra Python

Cree `.venv` exactamente en la raíz e instale `requirements-lock.txt`.

### Procesamiento lento

La configuración estable se ejecuta sobre CPU. El tiempo puede ser similar o superior a la duración del audio.

### Aviso sobre `pkg_resources`

CTranslate2 puede mostrar una advertencia de obsolescencia de `pkg_resources`. En el entorno reproducible utilizado no impide la ejecución.

## 12. Seguridad

La aplicación no incorpora autenticación. Utilice pseudónimos y datos de prueba. MedScribe es un prototipo académico y no debe desplegarse en un entorno clínico real sin medidas adicionales de seguridad, privacidad, auditoría y control de acceso.
