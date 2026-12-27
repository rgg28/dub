import os
import sys
import subprocess
from pathlib import Path

# Debe establecerse antes de importar Coqui TTS.
os.environ["COQUI_TOS_AGREED"] = "1"


class MotorDoblaje:
    def __init__(self, hf_token="", callback_progreso=None):
        self.callback = callback_progreso
        self.hf_token = hf_token.strip()

        # PyTorch se importa al iniciar el doblaje, no al abrir la interfaz.
        import torch

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.compute_type = "float16" if self.device == "cuda" else "int8"

        # Localiza FFmpeg junto al programa portable.
        if getattr(sys, "frozen", False):
            carpeta_programa = Path(sys.executable).resolve().parent
        else:
            carpeta_programa = Path(__file__).resolve().parent

        ffmpeg_local = carpeta_programa / "bin" / "ffmpeg.exe"

        if ffmpeg_local.is_file():
            self.ffmpeg_path = str(ffmpeg_local)
        else:
            self.ffmpeg_path = "ffmpeg"

        self.creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    def notificar(self, porcentaje, mensaje):
        if self.callback:
            self.callback(porcentaje, mensaje)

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
            detalle = resultado.stderr.strip() or resultado.stdout.strip()
            raise RuntimeError(
                "FFmpeg terminó con un error:\n" + detalle[-3000:]
            )

    def separar_voces(self, audio_orig, work_dir):
        """
        Demucs se ejecuta mediante su API Python.
        No depende de que demucs.exe esté en el PATH de Windows.
        """
        self.notificar(
            0.20,
            "Separando voces y música. Si es la primera vez, se descargará Demucs..."
        )

        import sys
        from demucs.separate import main as demucs_main

        argumentos_originales = sys.argv[:]

        try:
            sys.argv = [
                "demucs",
                "--two-stems=vocals",
                "-n", "htdemucs",
                "-o", work_dir,
                audio_orig
            ]

            demucs_main()

        finally:
            sys.argv = argumentos_originales

        carpeta_resultado = (
            Path(work_dir) / "htdemucs" / Path(audio_orig).stem
        )

        vocals_path = carpeta_resultado / "vocals.wav"
        no_vocals_path = carpeta_resultado / "no_vocals.wav"

        if not vocals_path.is_file() or not no_vocals_path.is_file():
            raise RuntimeError(
                "Demucs terminó, pero no se encontraron los archivos "
                "vocals.wav y no_vocals.wav."
            )

        return str(vocals_path), str(no_vocals_path)

    def procesar(self, video_entrada, video_salida, idioma="es"):
        from pathlib import Path

        # Los modelos no se descargan al abrir el programa.
        # Cada biblioteca los descargará cuando se cargue por primera vez.

        import whisperx
        from pydub import AudioSegment
        from deep_translator import GoogleTranslator

        video_entrada = str(Path(video_entrada).resolve())
        video_salida = str(Path(video_salida).resolve())

        if not Path(video_entrada).is_file():
            raise FileNotFoundError(
                f"No se encuentra el video de entrada:\n{video_entrada}"
            )

        work_dir = str(Path(video_salida).parent / "temp_doblaje")
        os.makedirs(work_dir, exist_ok=True)

        audio_orig = os.path.join(work_dir, "orig.wav")

        # ---------------------------------------------------------
        # 1. Extracción del audio
        # ---------------------------------------------------------
        self.notificar(
            0.05,
            f"Iniciando motor en {self.device.upper()}..."
        )

        self.notificar(0.10, "Extrayendo pista de audio...")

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
            raise RuntimeError("No se pudo extraer el audio del video.")

        # ---------------------------------------------------------
        # 2. Separación de voces y música con Demucs
        # ---------------------------------------------------------
        vocals_path, no_vocals_path = self.separar_voces(
            audio_orig,
            work_dir
        )

        # ---------------------------------------------------------
        # 3. Transcripción con WhisperX
        # ---------------------------------------------------------
        self.notificar(
            0.30,
            "Cargando Whisper Medium. Si es la primera vez, se descargará..."
        )

        model = whisperx.load_model(
            "medium",
            self.device,
            compute_type=self.compute_type
        )

        self.notificar(0.38, "Transcribiendo diálogos...")

        audio_wx = whisperx.load_audio(vocals_path)

        result = model.transcribe(
            audio_wx,
            batch_size=8 if self.device == "cuda" else 2
        )

        if not result.get("segments"):
            raise RuntimeError(
                "WhisperX no detectó diálogos en el video."
            )

        # ---------------------------------------------------------
        # 4. Alineación temporal
        # ---------------------------------------------------------
        idioma_detectado = result["language"]

        self.notificar(
            0.43,
            "Cargando modelo de alineación para el idioma detectado..."
        )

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

        # Liberar referencias a modelos que ya no se necesitan.
        del model
        del model_a

        # ---------------------------------------------------------
        # 5. Identificación opcional de personajes
        # ---------------------------------------------------------
        if self.hf_token:
            self.notificar(
                0.47,
                "Cargando modelo de identificación de personajes..."
            )

            diarize_model = whisperx.DiarizationPipeline(
                use_auth_token=self.hf_token,
                device=self.device
            )

            diarize_segments = diarize_model(audio_wx)

            result = whisperx.assign_word_speakers(
                diarize_segments,
                result
            )

            del diarize_model

        segments = result["segments"]
        vocals_audio = AudioSegment.from_wav(vocals_path)

        # ---------------------------------------------------------
        # 6. Crear muestras de voz por personaje
        # ---------------------------------------------------------
        self.notificar(
            0.52,
            "Preparando muestras de voz de los personajes..."
        )

        muestras_personajes = {}

        for seg in segments:
            speaker = seg.get("speaker", "DEFAULT")

            duracion = seg["end"] - seg["start"]

            if 2.0 <= duracion <= 15.0:
                actual_mejor = muestras_personajes.get(
                    speaker,
                    (0, None)
                )[0]

                if duracion > actual_mejor:
                    start_ms = max(0, int(seg["start"] * 1000))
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

                    vocals_audio[start_ms:end_ms].export(
                        ref_path,
                        format="wav"
                    )

                    muestras_personajes[speaker] = (
                        duracion,
                        ref_path
                    )

        # ---------------------------------------------------------
        # 7. Cargar XTTS-v2 solamente cuando se necesita
        # ---------------------------------------------------------
        self.notificar(
            0.60,
            "Cargando XTTS-v2. Si es la primera vez, se descargará..."
        )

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

        # ---------------------------------------------------------
        # 8. Traducir y generar las voces
        # ---------------------------------------------------------
        for i, seg in enumerate(segments):
            progreso = 0.62 + (
                0.28 * (i / max(total, 1))
            )

            self.notificar(
                progreso,
                f"Traduciendo y clonando diálogo {i + 1} de {total}..."
            )

            texto = seg.get("text", "").strip()

            start_ms = max(0, int(seg["start"] * 1000))

            duracion_ms = int(
                (seg["end"] - seg["start"]) * 1000
            )

            if not texto or duracion_ms < 500:
                continue

            speaker = seg.get("speaker", "DEFAULT")

            ref_wav = muestras_personajes.get(
                speaker,
                (0, None)
            )[1]

            # Si no hay muestra del personaje, utilizar un fragmento
            # de la pista vocal como referencia.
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

                vocals_audio[start_ms:fin].export(
                    ref_wav,
                    format="wav"
                )

            try:
                traducido = translator.translate(texto)

                if not traducido:
                    raise RuntimeError("La traducción está vacía.")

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

                voz = AudioSegment.from_wav(tts_out)

                # Acelerar moderadamente las frases demasiado largas.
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

                    voz = AudioSegment.from_wav(tts_fast)

                pista_voces = pista_voces.overlay(
                    voz,
                    position=start_ms
                )

                dialogos_generados += 1

            except Exception as error:
                errores_dialogos.append(
                    f"Diálogo {i + 1}: {error}"
                )

        if dialogos_generados == 0:
            detalle = "\n".join(errores_dialogos[:5])

            raise RuntimeError(
                "No se pudo generar ningún diálogo.\n\n"
                + detalle
            )

        # ---------------------------------------------------------
        # 9. Mezcla de voces y audio de fondo
        # ---------------------------------------------------------
        self.notificar(
            0.92,
            "Mezclando voces, música y efectos..."
        )

        fondo = AudioSegment.from_wav(no_vocals_path)

        mezcla = fondo.overlay(pista_voces)

        audio_final = os.path.join(
            work_dir,
            "final.wav"
        )

        mezcla.export(
            audio_final,
            format="wav"
        )

        # ---------------------------------------------------------
        # 10. Renderizar video final
        # ---------------------------------------------------------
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
                "FFmpeg terminó, pero no se encontró el video final."
            )

        self.notificar(
            1.0,
            f"Doblaje completado. Diálogos generados: {dialogos_generados}."
        )

        if errores_dialogos:
            self.notificar(
                1.0,
                f"Doblaje terminado con {len(errores_dialogos)} "
                "diálogo(s) que no pudieron procesarse."
            )
