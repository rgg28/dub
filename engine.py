import os
import subprocess
import torch
import whisperx
from deep_translator import GoogleTranslator
from TTS.api import TTS
from pydub import AudioSegment

os.environ["COQUI_TOS_AGREED"] = "1"

class MotorDoblaje:
    def __init__(self, hf_token="", callback_progreso=None):
        self.callback = callback_progreso
        self.hf_token = hf_token.strip()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.compute_type = "float16" if self.device == "cuda" else "int8"
        self.ffmpeg_path = os.path.join("bin", "ffmpeg.exe") if os.path.exists("bin/ffmpeg.exe") else "ffmpeg"

    def notificar(self, porcentaje, mensaje):
        if self.callback:
            self.callback(porcentaje, mensaje)

    def procesar(self, video_entrada, video_salida, idioma="es"):
        work_dir = "temp_doblaje"
        os.makedirs(work_dir, exist_ok=True)
        audio_orig = os.path.join(work_dir, "orig.wav")

        self.notificar(0.05, f"Iniciando motor en {self.device.upper()}...")

        # 1. Extraer audio
        self.notificar(0.10, "Extrayendo pista de audio...")
        subprocess.run([
            self.ffmpeg_path, "-y", "-i", video_entrada, "-vn",
            "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", audio_orig
        ], creationflags=subprocess.CREATE_NO_WINDOW)

        # 2. Separar voces de música/efectos con Demucs
        self.notificar(0.20, "Separando voces de música y efectos (Demucs)...")
        subprocess.run([
            "demucs", "--two-stems=vocals", "-o", work_dir, audio_orig
        ], creationflags=subprocess.CREATE_NO_WINDOW)

        vocals_path = os.path.join(work_dir, "htdemucs", "orig", "vocals.wav")
        no_vocals_path = os.path.join(work_dir, "htdemucs", "orig", "no_vocals.wav")

        # 3. Transcripción y alineación con WhisperX
        self.notificar(0.35, "Transcribiendo diálogos con precisión...")
        model = whisperx.load_model("medium", self.device, compute_type=self.compute_type)
        audio_wx = whisperx.load_audio(vocals_path)
        result = model.transcribe(audio_wx, batch_size=8 if self.device == "cuda" else 2)

        model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=self.device)
        result = whisperx.align(result["segments"], model_a, metadata, audio_wx, self.device, return_char_alignments=False)

        # 4. Diarización (Identificación de personajes)
        if self.hf_token:
            self.notificar(0.45, "Identificando personajes (Diarización)...")
            diarize_model = whisperx.DiarizationPipeline(use_auth_token=self.hf_token, device=self.device)
            diarize_segments = diarize_model(audio_wx)
            result = whisperx.assign_word_speakers(diarize_segments, result)

        segments = result["segments"]
        vocals_audio = AudioSegment.from_wav(vocals_path)

        # 5. Extraer la mejor muestra maestra de voz por cada personaje
        self.notificar(0.52, "Extrayendo perfiles de voz de cada actor...")
        muestras_personajes = {}
        for seg in segments:
            speaker = seg.get("speaker", "DEFAULT")
            duracion = seg["end"] - seg["start"]
            if duracion >= 2.0:
                actual_mejor = muestras_personajes.get(speaker, (0, None))[0]
                if duracion > actual_mejor and duracion <= 15.0:
                    start_ms = int(seg["start"] * 1000)
                    end_ms = int(seg["end"] * 1000)
                    ref_path = os.path.join(work_dir, f"ref_{speaker}.wav")
                    vocals_audio[start_ms:end_ms].export(ref_path, format="wav")
                    muestras_personajes[speaker] = (duracion, ref_path)

        # 6. Clonación de voz con XTTS-v2
        self.notificar(0.60, "Cargando modelo de clonación XTTS-v2...")
        tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(self.device)
        translator = GoogleTranslator(source='auto', target=idioma)
        pista_voces = AudioSegment.silent(duration=len(vocals_audio))

        total = len(segments)
        for i, seg in enumerate(segments):
            progreso = 0.62 + (0.28 * (i / max(total, 1)))
            self.notificar(progreso, f"Clonando diálogo {i+1} de {total}...")

            texto = seg["text"].strip()
            start_ms = int(seg["start"] * 1000)
            duracion_ms = int((seg["end"] - seg["start"]) * 1000)

            if not texto or duracion_ms < 500:
                continue

            speaker = seg.get("speaker", "DEFAULT")
            ref_wav = muestras_personajes.get(speaker, (0, None))[1]

            # Respaldo si el personaje solo habló frases muy cortas
            if not ref_wav or not os.path.exists(ref_wav):
                ref_wav = os.path.join(work_dir, "ref_temp.wav")
                vocals_audio[start_ms:min(len(vocals_audio), start_ms + max(duracion_ms, 4000))].export(ref_wav, format="wav")

            try:
                traducido = translator.translate(texto)
                tts_out = os.path.join(work_dir, "tts.wav")
                tts.tts_to_file(text=traducido, speaker_wav=ref_wav, language=idioma, file_path=tts_out)

                voz = AudioSegment.from_wav(tts_out)
                if len(voz) > duracion_ms:
                    factor = min(len(voz) / duracion_ms, 1.35)
                    tts_fast = os.path.join(work_dir, "tts_fast.wav")
                    subprocess.run([
                        self.ffmpeg_path, "-y", "-i", tts_out, "-filter:a", f"atempo={factor}", tts_fast
                    ], creationflags=subprocess.CREATE_NO_WINDOW)
                    voz = AudioSegment.from_wav(tts_fast)

                pista_voces = pista_voces.overlay(voz, position=start_ms)
            except Exception:
                continue

        # 7. Mezcla final
        self.notificar(0.92, "Mezclando audio y renderizando video final...")
        fondo = AudioSegment.from_wav(no_vocals_path)
        mezcla = fondo.overlay(pista_voces)
        audio_final = os.path.join(work_dir, "final.wav")
        mezcla.export(audio_final, format="wav")

        subprocess.run([
            self.ffmpeg_path, "-y", "-i", video_entrada, "-i", audio_final,
            "-c:v", "copy", "-map", "0:v:0", "-map", "1:a:0", "-shortest", video_salida
        ], creationflags=subprocess.CREATE_NO_WINDOW)

        self.notificar(1.0, "¡Doblaje completado con éxito!")
