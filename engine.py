import os
import sys
import time
import subprocess
import logging
import importlib
import threading
import traceback
import datetime

from pathlib import Path
from contextlib import contextmanager

# Debe establecerse antes de importar Coqui TTS.
os.environ["COQUI_TOS_AGREED"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"


class SalidaSegura:
    """Evita errores de stdout/stderr en PyInstaller --windowed."""

    encoding = "utf-8"
    errors = "replace"

    def write(self, texto):
        return len(texto) if texto is not None else 0

    def flush(self):
        pass

    def isatty(self):
        return False

    def writable(self):
        return True

    def readable(self):
        return False

    def seekable(self):
        return False


class MonitorDescargas:
    """Convierte las actualizaciones de tqdm en eventos para la interfaz."""

    def __init__(self, callback, etapa, inicio, fin):
        from tqdm.auto import tqdm

        self.callback = callback
        self.etapa = etapa
        self.inicio = inicio
        self.fin = fin
        self.tqdm_original = tqdm
        self.clase = self._crear_clase(tqdm)

    @staticmethod
    def formato_bytes(valor):
        if valor is None:
            return "desconocido"

        valor = float(valor)
        unidades = ["B", "KB", "MB", "GB", "TB"]

        for unidad in unidades:
            if valor < 1024:
                return f"{valor:.1f} {unidad}"
            valor /= 1024

        return f"{valor:.1f} PB"

    def _crear_clase(self, tqdm_original):
        monitor = self

        class TqdmMonitor(tqdm_original):

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)

                self._monitor_inicio = time.monotonic()
                self._monitor_ultimo = 0
                self._monitor_n_anterior = 0
                self._monitor_velocidad = 0

                monitor.actualizar(self, forzar=True)

            def update(self, n=1):
                resultado = super().update(n)
                monitor.actualizar(self)
                return resultado

            def refresh(self, *args, **kwargs):
                resultado = super().refresh(*args, **kwargs)
                monitor.actualizar(self)
                return resultado

            def close(self):
                try:
                    monitor.actualizar(self, forzar=True)
                finally:
                    super().close()

        return TqdmMonitor

    def actualizar(self, barra, forzar=False):

        if not self.callback:
            return

        ahora = time.monotonic()

        if not forzar and ahora - barra._monitor_ultimo < 0.4:
            return

        bytes_actuales = getattr(barra, "n", 0)
        bytes_totales = getattr(barra, "total", None)

        diferencia = bytes_actuales - barra._monitor_n_anterior

        intervalo = max(
            ahora - barra._monitor_ultimo,
            0.001
        )

        velocidad_instantanea = (
            diferencia / intervalo
            if barra._monitor_ultimo else 0
        )

        if velocidad_instantanea > 0:
            barra._monitor_velocidad = velocidad_instantanea

        barra._monitor_n_anterior = bytes_actuales
        barra._monitor_ultimo = ahora

        descargado = self.formato_bytes(bytes_actuales)
        velocidad = (
            self.formato_bytes(barra._monitor_velocidad) + "/s"
        )

        if bytes_totales and bytes_totales > 0:

            porcentaje = min(
                100,
                max(0, bytes_actuales / bytes_totales * 100)
            )

            progreso_general = (
                self.inicio
                + (self.fin - self.inicio)
                * porcentaje / 100
            )

            total_texto = self.formato_bytes(bytes_totales)

            mensaje = (
                f"Descargando {self.etapa}: "
                f"{descargado} / {total_texto} | "
                f"{porcentaje:.1f}% | {velocidad}"
            )

        else:

            progreso_general = self.inicio

            mensaje = (
                f"Descargando {self.etapa}: "
                f"{descargado} | {velocidad} "
                "(tamaño total desconocido)"
            )

        self.callback(progreso_general, mensaje)


class MotorDoblaje:

    def __init__(self, hf_token="", callback_progreso=None):

        self.callback = callback_progreso
        self.hf_token = hf_token.strip()

        import torch

        self.torch = torch

        self.device = (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.compute_type = (
            "float16" if self.device == "cuda" else "int8"
        )

        if getattr(sys, "frozen", False):
            carpeta_programa = Path(
                sys.executable
            ).resolve().parent
        else:
            carpeta_programa = Path(
                __file__
            ).resolve().parent

        candidatos_ffmpeg = [
            carpeta_programa / "bin" / "ffmpeg.exe",
            carpeta_programa / "_internal" / "bin" / "ffmpeg.exe",
            carpeta_programa / "ffmpeg.exe",
            carpeta_programa / "_internal" / "ffmpeg.exe",
        ]

        self.ffmpeg_path = next(
            (
                str(ruta)
                for ruta in candidatos_ffmpeg
                if ruta.is_file()
            ),
            "ffmpeg"
        )

        self.creation_flags = getattr(
            subprocess,
            "CREATE_NO_WINDOW",
            0
        )

    # ---------------------------------------------------------
    # NOTIFICACIONES
    # ---------------------------------------------------------

    def notificar(self, porcentaje, mensaje):

        if self.callback:
            try:
                self.callback(porcentaje, mensaje)
            except Exception:
                logging.exception(
                    "Error notificando progreso a la interfaz"
                )

    # ---------------------------------------------------------
    # MONITOR DE DESCARGAS
    # ---------------------------------------------------------

    @contextmanager
    def monitor_descargas(
        self,
        etapa,
        inicio,
        fin,
        torch_hub=False
    ):

        monitor = MonitorDescargas(
            self.callback,
            etapa,
            inicio,
            fin
        )

        original = monitor.tqdm_original
        nueva_clase = monitor.clase

        modificaciones = []

        def reemplazar(modulo, atributo):

            if modulo is None:
                return

            try:
                valor = getattr(modulo, atributo)

                if valor is original:

                    modificaciones.append(
                        (modulo, atributo, valor)
                    )

                    setattr(
                        modulo,
                        atributo,
                        nueva_clase
                    )

            except Exception:
                pass

        try:

            for nombre in [
                "tqdm",
                "tqdm.auto",
                "tqdm.std",
            ]:

                try:
                    modulo = importlib.import_module(nombre)
                    reemplazar(modulo, "tqdm")
                except Exception:
                    pass

            if torch_hub:
                reemplazar(
                    self.torch.hub,
                    "tqdm"
                )

            for nombre in [
                "huggingface_hub.file_download",
                "huggingface_hub.utils.tqdm",
                "huggingface_hub._snapshot_download",
            ]:

                try:
                    modulo = importlib.import_module(nombre)
                    reemplazar(modulo, "tqdm")
                    reemplazar(modulo, "hf_tqdm")
                except Exception:
                    pass

            for nombre, modulo in list(sys.modules.items()):

                if nombre.startswith("TTS"):
                    reemplazar(modulo, "tqdm")

            yield

        finally:

            for modulo, atributo, valor_original in reversed(
                modificaciones
            ):

                try:
                    setattr(
                        modulo,
                        atributo,
                        valor_original
                    )
                except Exception:
                    pass

    # ---------------------------------------------------------
    # MONITOR REAL DE DEMUCS
    # ---------------------------------------------------------

    @contextmanager
    def monitor_demucs(self, registrar):

        detener = threading.Event()

        estado = {
            "inicio": time.monotonic(),
            "ultimo_cpu": time.process_time(),
            "ultimo_aviso": 0
        }

        def vigilar():

            while not detener.wait(5):

                ahora = time.monotonic()
                cpu_actual = time.process_time()

                diferencia_cpu = (
                    cpu_actual - estado["ultimo_cpu"]
                )

                estado["ultimo_cpu"] = cpu_actual

                transcurrido = int(
                    ahora - estado["inicio"]
                )

                if diferencia_cpu >= 0.05:

                    mensaje = (
                        "Demucs: CPU activa | "
                        f"tiempo transcurrido: {transcurrido}s"
                    )

                else:

                    mensaje = (
                        "Demucs: sin actividad de CPU detectable | "
                        f"tiempo transcurrido: {transcurrido}s. "
                        "Puede estar esperando descarga, memoria o disco."
                    )

                registrar(
                    mensaje,
                    progreso=0.20
                )

        hilo = threading.Thread(
            target=vigilar,
            daemon=True,
            name="DemucsMonitor"
        )

        hilo.start()

        try:
            yield
        finally:
            detener.set()
            hilo.join(timeout=2)

    # ---------------------------------------------------------
    # FFmpeg
    # ---------------------------------------------------------

    def ejecutar_ffmpeg(self, argumentos):

        comando = [self.ffmpeg_path] + argumentos

        resultado = subprocess.run(
            comando,
            creationflags=self.creation_flags,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace"
        )

        if resultado.returncode != 0:

            detalle = (
                resultado.stderr.strip()
                or resultado.stdout.strip()
            )

            raise RuntimeError(
                "FFmpeg terminó con un error:\n"
                + detalle[-3000:]
            )

    # ---------------------------------------------------------
    # DEMUCS CON REGISTRO DE DIAGNÓSTICO
    # ---------------------------------------------------------

    def separar_voces(self, audio_orig, work_dir):

        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

        log_path = work_dir / "demucs.log"

        lock_log = threading.Lock()

        def registrar(mensaje, progreso=0.20):

            linea = (
                f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] "
                f"{mensaje}"
            )

            with lock_log:

                try:
                    with open(
                        log_path,
                        "a",
                        encoding="utf-8"
                    ) as archivo:

                        archivo.write(linea + "\n")
                        archivo.flush()

                except Exception:
                    pass

            self.notificar(progreso, mensaje)

        audio_path = Path(audio_orig)

        registrar("Iniciando diagnóstico de Demucs.")
        registrar(f"Audio: {audio_path}")
        registrar(f"Directorio: {work_dir}")
        registrar(f"Dispositivo: {self.device}")

        if not audio_path.is_file():

            raise FileNotFoundError(
                f"No existe el audio: {audio_path}"
            )

        registrar(
            f"Tamaño del audio: "
            f"{audio_path.stat().st_size} bytes"
        )

        stdout_original = sys.stdout
        stderr_original = sys.stderr
        argumentos_originales = sys.argv[:]

        try:

            registrar("Importando Demucs.")

            from demucs.separate import main as demucs_main

            registrar("Importación de Demucs completada.")

            registrar("Comprobando modelo htdemucs.")

            sys.argv = [
                "demucs",
                "--two-stems=vocals",
                "-n",
                "htdemucs",
                "-o",
                str(work_dir),
                str(audio_path)
            ]

            # Capturar también los mensajes de Demucs en PyInstaller.
            # El mismo archivo recibe stdout y stderr.
            registro_salida = open(
                log_path,
                "a",
                encoding="utf-8",
                buffering=1
            )

            try:

                sys.stdout = registro_salida
                sys.stderr = registro_salida

                registrar(
                    "Iniciando demucs_main()."
                )

                with self.monitor_demucs(registrar):
                    demucs_main()

                registrar(
                    "demucs_main() terminó sin excepciones.",
                    progreso=0.29
                )

            finally:

                sys.stdout = stdout_original
                sys.stderr = stderr_original

                registro_salida.close()

        except Exception as error:

            registrar(
                f"ERROR: {type(error).__name__}: {error}"
            )

            registrar(
                traceback.format_exc()
            )

            logging.exception(
                "Error durante la separación con Demucs"
            )

            raise RuntimeError(
                f"Falló la separación con Demucs.\n"
                f"Consultá el registro:\n{log_path}\n\n"
                f"Error: {error}"
            ) from error

        finally:

            sys.argv = argumentos_originales
            sys.stdout = stdout_original
            sys.stderr = stderr_original

        carpeta_resultado = (
            work_dir
            / "htdemucs"
            / audio_path.stem
        )

        vocals_path = carpeta_resultado / "vocals.wav"
        no_vocals_path = carpeta_resultado / "no_vocals.wav"

        registrar(
            f"Buscando resultados en: {carpeta_resultado}"
        )

        if not vocals_path.is_file():

            registrar(
                "ERROR: no se encontró vocals.wav."
            )

            raise RuntimeError(
                "Demucs terminó, pero no generó vocals.wav.\n"
                f"Revisá el diagnóstico:\n{log_path}"
            )

        if not no_vocals_path.is_file():

            registrar(
                "ERROR: no se encontró no_vocals.wav."
            )

            raise RuntimeError(
                "Demucs terminó, pero no generó no_vocals.wav.\n"
                f"Revisá el diagnóstico:\n{log_path}"
            )

        registrar(
            "Se encontraron vocals.wav y no_vocals.wav.",
            progreso=0.30
        )

        registrar(
            "Separación de voces completada correctamente.",
            progreso=0.30
        )

        return str(vocals_path), str(no_vocals_path)

    # ---------------------------------------------------------
    # PROCESAMIENTO PRINCIPAL
    # ---------------------------------------------------------

    def procesar(
        self,
        video_entrada,
        video_salida,
        idioma="es"
    ):

        from pydub import AudioSegment
        from deep_translator import GoogleTranslator

        video_entrada = str(
            Path(video_entrada).resolve()
        )

        video_salida = str(
            Path(video_salida).resolve()
        )

        if not Path(video_entrada).is_file():

            raise FileNotFoundError(
                f"No se encuentra el video:\n{video_entrada}"
            )

        work_dir = str(
            Path(video_salida).parent / "temp_doblaje"
        )

        os.makedirs(work_dir, exist_ok=True)

        audio_orig = os.path.join(
            work_dir,
            "orig.wav"
        )

        # -----------------------------------------------------
        # 1. EXTRACCIÓN DE AUDIO
        # -----------------------------------------------------

        self.notificar(
            0.05,
            f"Iniciando motor en {self.device.upper()}..."
        )

        self.notificar(
            0.10,
            "Extrayendo pista de audio..."
        )

        self.ejecutar_ffmpeg([
            "-y",
            "-i", video_entrada,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "44100",
            "-ac", "2",
            audio_orig
        ])

        if not Path(audio_orig).is_file():

            raise RuntimeError(
                "No se pudo extraer el audio del video."
            )

        # -----------------------------------------------------
        # 2. DEMUCS
        # -----------------------------------------------------

        vocals_path, no_vocals_path = self.separar_voces(
            audio_orig,
            work_dir
        )

        # -----------------------------------------------------
        # 3. WHISPERX
        # -----------------------------------------------------

        self.notificar(
            0.30,
            "WhisperX Medium: comprobando modelo y caché..."
        )

        import whisperx

        with self.monitor_descargas(
            "WhisperX Medium",
            0.30,
            0.38
        ):

            model = whisperx.load_model(
                "medium",
                self.device,
                compute_type=self.compute_type
            )

        self.notificar(
            0.38,
            "WhisperX: transcribiendo diálogos..."
        )

        audio_wx = whisperx.load_audio(
            vocals_path
        )

        result = model.transcribe(
            audio_wx,
            batch_size=8 if self.device == "cuda" else 2
        )

        if not result.get("segments"):

            raise RuntimeError(
                "WhisperX no detectó diálogos."
            )

        # -----------------------------------------------------
        # 4. ALINEACIÓN
        # -----------------------------------------------------

        idioma_detectado = result["language"]

        self.notificar(
            0.43,
            "WhisperX: cargando modelo de alineación..."
        )

        with self.monitor_descargas(
            "Modelo de alineación",
            0.43,
            0.46
        ):

            model_a, metadata = whisperx.load_align_model(
                language_code=idioma_detectado,
                device=self.device
            )

        result = whisperx.align(
            result["segments"],
            model_a,
            metadata,
            audio_wx,
            self.device,
            return_char_alignments=False
        )

        del model
        del model_a

        # -----------------------------------------------------
        # 5. IDENTIFICACIÓN DE PERSONAJES
        # -----------------------------------------------------

        if self.hf_token:

            self.notificar(
                0.47,
                "WhisperX: cargando identificación de personajes..."
            )

            with self.monitor_descargas(
                "Identificación de personajes",
                0.47,
                0.51
            ):

                diarize_model = whisperx.DiarizationPipeline(
                    use_auth_token=self.hf_token,
                    device=self.device
                )

                diarize_segments = diarize_model(
                    audio_wx
                )

            result = whisperx.assign_word_speakers(
                diarize_segments,
                result
            )

            del diarize_model

        segments = result["segments"]

        vocals_audio = AudioSegment.from_wav(
            vocals_path
        )

        # -----------------------------------------------------
        # 6. MUESTRAS DE VOZ
        # -----------------------------------------------------

        self.notificar(
            0.52,
            "Preparando muestras de voz de los personajes..."
        )

        muestras_personajes = {}

        for seg in segments:

            speaker = seg.get(
                "speaker",
                "DEFAULT"
            )

            duracion = seg["end"] - seg["start"]

            if 2.0 <= duracion <= 15.0:

                actual_mejor = muestras_personajes.get(
                    speaker,
                    (0, None)
                )[0]

                if duracion > actual_mejor:

                    start_ms = max(
                        0,
                        int(seg["start"] * 1000)
                    )

                    end_ms = min(
                        len(vocals_audio),
                        int(seg["end"] * 1000)
                    )

                    if end_ms <= start_ms:
                        continue

                    ref_path = os.path.join(
                        work_dir,
                        f"ref_{speaker}.wav"
                    )

                    vocals_audio[
                        start_ms:end_ms
                    ].export(
                        ref_path,
                        format="wav"
                    )

                    muestras_personajes[speaker] = (
                        duracion,
                        ref_path
                    )

        # -----------------------------------------------------
        # 7. XTTS-v2
        # -----------------------------------------------------

        self.notificar(
            0.60,
            "XTTS-v2: comprobando modelo y caché..."
        )

        with self.monitor_descargas(
            "XTTS-v2",
            0.60,
            0.62
        ):

            from TTS.api import TTS

            tts = TTS(
                "tts_models/multilingual/multi-dataset/xtts_v2"
            ).to(self.device)

        translator = GoogleTranslator(
            source="auto",
            target=idioma
        )

        pista_voces = AudioSegment.silent(
            duration=len(vocals_audio)
        )

        total = len(segments)

        dialogos_generados = 0
        errores_dialogos = []

        # -----------------------------------------------------
        # 8. TRADUCCIÓN Y CLONACIÓN
        # -----------------------------------------------------

        for i, seg in enumerate(segments):

            progreso = 0.62 + (
                0.28 * (i / max(total, 1))
            )

            self.notificar(
                progreso,
                f"Traduciendo y clonando diálogo "
                f"{i + 1} de {total}..."
            )

            texto = seg.get(
                "text",
                ""
            ).strip()

            start_ms = max(
                0,
                int(seg["start"] * 1000)
            )

            duracion_ms = int(
                (seg["end"] - seg["start"]) * 1000
            )

            if not texto or duracion_ms < 500:
                continue

            speaker = seg.get(
                "speaker",
                "DEFAULT"
            )

            ref_wav = muestras_personajes.get(
                speaker,
                (0, None)
            )[1]

            if not ref_wav or not os.path.isfile(ref_wav):

                ref_wav = os.path.join(
                    work_dir,
                    "ref_temp.wav"
                )

                fin = min(
                    len(vocals_audio),
                    start_ms + max(duracion_ms, 4000)
                )

                if fin <= start_ms:
                    continue

                vocals_audio[
                    start_ms:fin
                ].export(
                    ref_wav,
                    format="wav"
                )

            try:

                traducido = translator.translate(
                    texto
                )

                if not traducido:

                    raise RuntimeError(
                        "La traducción está vacía."
                    )

                tts_out = os.path.join(
                    work_dir,
                    f"tts_{i}.wav"
                )

                tts.tts_to_file(
                    text=traducido,
                    speaker_wav=ref_wav,
                    language=idioma,
                    file_path=tts_out
                )

                if not Path(tts_out).is_file():

                    raise RuntimeError(
                        "XTTS no generó el archivo de audio."
                    )

                voz = AudioSegment.from_wav(
                    tts_out
                )

                if len(voz) > duracion_ms:

                    factor = min(
                        len(voz) / max(duracion_ms, 1),
                        1.35
                    )

                    tts_fast = os.path.join(
                        work_dir,
                        f"tts_fast_{i}.wav"
                    )

                    self.ejecutar_ffmpeg([
                        "-y",
                        "-i", tts_out,
                        "-filter:a", f"atempo={factor}",
                        tts_fast
                    ])

                    voz = AudioSegment.from_wav(
                        tts_fast
                    )

                pista_voces = pista_voces.overlay(
                    voz,
                    position=start_ms
                )

                dialogos_generados += 1

            except Exception as error:

                errores_dialogos.append(
                    f"Diálogo {i + 1}: {error}"
                )

                logging.exception(
                    "Error generando diálogo %s",
                    i + 1
                )

        if dialogos_generados == 0:

            detalle = "\n".join(
                errores_dialogos[:5]
            )

            raise RuntimeError(
                "No se pudo generar ningún diálogo.\n\n"
                + detalle
            )

        # -----------------------------------------------------
        # 9. MEZCLA
        # -----------------------------------------------------

        self.notificar(
            0.92,
            "Mezclando voces, música y efectos..."
        )

        fondo = AudioSegment.from_wav(
            no_vocals_path
        )

        mezcla = fondo.overlay(
            pista_voces
        )

        audio_final = os.path.join(
            work_dir,
            "final.wav"
        )

        mezcla.export(
            audio_final,
            format="wav"
        )

        # -----------------------------------------------------
        # 10. RENDERIZADO
        # -----------------------------------------------------

        self.notificar(
            0.96,
            "Renderizando el video doblado..."
        )

        self.ejecutar_ffmpeg([
            "-y",
            "-i", video_entrada,
            "-i", audio_final,
            "-c:v", "copy",
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-shortest",
            video_salida
        ])

        if not Path(video_salida).is_file():

            raise RuntimeError(
                "No se encontró el video final."
            )

        self.notificar(
            1.0,
            f"Doblaje completado. "
            f"Diálogos generados: {dialogos_generados}."
        )

        if errores_dialogos:

            self.notificar(
                1.0,
                f"Doblaje terminado con "
                f"{len(errores_dialogos)} diálogo(s) "
                "que no pudieron procesarse."
            )
