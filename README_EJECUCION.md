# Ejecución local de MedScribe

## Requisitos

- Windows.
- .NET Framework 4.7.2.
- IIS Express.
- SQL Server o SQL Server Express.
- Python 3.12.
- FFmpeg instalado y disponible en PATH.

---

# Preparación de la base de datos

Ejecutar:

```
database/schema.sql
```

sobre una instancia de SQL Server.

El script crea automáticamente la base de datos:

```
TFG_Oncologia
```

---

# Configuración de Hugging Face

La diarización automática requiere un Access Token de Hugging Face.

1. Crear una cuenta gratuita en:

https://huggingface.co

2. Crear un Access Token.

3. Aceptar previamente las licencias de:

- pyannote/speaker-diarization-3.1
- pyannote/segmentation-3.0

4. Abrir:

```
app/Web.config
```

y modificar:

```xml
<add key="HuggingFaceToken" value="YOUR_HUGGINGFACE_TOKEN"/>
```

---

# Preparación del entorno Python

Crear un entorno virtual:

```bash
python -m venv .venv
```

Activarlo:

Windows

```bash
.venv\Scripts\activate
```

---

## Instalación recomendada

Instalar exactamente el mismo entorno utilizado durante el desarrollo:

```bash
pip install -r requirements-lock.txt
```

---

## Instalación simplificada

Alternativamente puede utilizarse:

```bash
pip install -r requirements.txt
```

---

# Ejecución

Desde la raíz del proyecto ejecutar:

```
iniciar_medscribe.bat
```

La aplicación quedará disponible en:

```
http://localhost:8080/Consulta/Start
```

---

# Flujo de uso

1. Introducir pseudónimo de médico y paciente.
2. Grabar la consulta.
3. Añadir información clínica complementaria.
4. Asignar los locutores.
5. Esperar la generación del resumen.
6. Revisar y completar el informe.
7. Dictar campos individuales si se desea.
8. Revisar la vista previa.
9. Confirmar la versión final.

---

# Notas

Los archivos temporales generados por el pipeline se almacenan automáticamente en:

```
%TEMP%\TFG_Oncologia\consultas
```

El audio original se conserva en la base de datos SQL Server.

El pipeline ejecuta automáticamente:

- conversión mediante FFmpeg;
- transcripción WhisperX;
- alineación temporal;
- diarización;
- resumen automático;
- transcripción de dictados.

Si la aplicación no se abre automáticamente, acceder manualmente a:

```
http://localhost:8080/Consulta/Start
```