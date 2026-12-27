import os
import threading
import traceback
import customtkinter as ctk

from tkinter import filedialog, messagebox
from pathlib import Path

from engine import MotorDoblaje


ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class AppDoblaje(ctk.CTk):

    def __init__(self):
        super().__init__()

        self.title("DobladorIA - AI Movie Dubber Pro")
        self.geometry("720x680")
        self.minsize(600, 520)
        self.resizable(True, True)

        self.archivo_entrada = ""
        self.procesando = False
        self.animaciones = {}
        self.etapas_estado = {}

        self.etapas = [
            ("Demucs", "Separación de voces y música"),
            ("WhisperX Medium", "Reconocimiento y transcripción"),
            ("XTTS-v2", "Generación de voces dobladas"),
        ]

        for nombre, _ in self.etapas:
            self.etapas_estado[nombre] = "pendiente"

        self.crear_interfaz()

    # ---------------------------------------------------------
    # INTERFAZ PRINCIPAL
    # ---------------------------------------------------------

    def crear_interfaz(self):

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Área desplazable: todo el contenido variable va aquí.
        self.contenido = ctk.CTkScrollableFrame(
            self,
            corner_radius=0,
            fg_color="transparent"
        )
        self.contenido.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=12,
            pady=(10, 5)
        )

        self.contenido.grid_columnconfigure(0, weight=1)

        # -----------------------------------------------------
        # TÍTULO
        # -----------------------------------------------------

        self.titulo = ctk.CTkLabel(
            self.contenido,
            text="AI MOVIE DUBBER PRO",
            font=ctk.CTkFont(size=25, weight="bold")
        )
        self.titulo.pack(pady=(10, 3))

        self.subtitulo = ctk.CTkLabel(
            self.contenido,
            text="Doblaje de videos mediante inteligencia artificial",
            font=ctk.CTkFont(size=12),
            text_color="gray"
        )
        self.subtitulo.pack(pady=(0, 18))

        # -----------------------------------------------------
        # ARCHIVO DE ENTRADA
        # -----------------------------------------------------

        self.label_video = ctk.CTkLabel(
            self.contenido,
            text="Video de entrada",
            font=ctk.CTkFont(size=14, weight="bold")
        )
        self.label_video.pack(anchor="w", padx=35, pady=(5, 5))

        self.frame_archivo = ctk.CTkFrame(
            self.contenido,
            fg_color="transparent"
        )
        self.frame_archivo.pack(fill="x", padx=35)

        self.frame_archivo.grid_columnconfigure(0, weight=1)

        self.entry_video = ctk.CTkEntry(
            self.frame_archivo,
            placeholder_text="Seleccioná un archivo de video..."
        )
        self.entry_video.grid(
            row=0,
            column=0,
            sticky="ew",
            padx=(0, 8)
        )

        self.btn_video = ctk.CTkButton(
            self.frame_archivo,
            text="Examinar",
            width=100,
            command=self.seleccionar_video
        )
        self.btn_video.grid(row=0, column=1)

        # -----------------------------------------------------
        # IDIOMA
        # -----------------------------------------------------

        self.label_idioma = ctk.CTkLabel(
            self.contenido,
            text="Idioma de doblaje",
            font=ctk.CTkFont(size=14, weight="bold")
        )
        self.label_idioma.pack(anchor="w", padx=35, pady=(15, 5))

        self.idioma = ctk.CTkOptionMenu(
            self.contenido,
            values=["es", "en", "pt", "fr", "it"],
            width=180
        )
        self.idioma.set("es")
        self.idioma.pack(anchor="w", padx=35)

        # -----------------------------------------------------
        # TOKEN HUGGING FACE
        # -----------------------------------------------------

        self.label_token = ctk.CTkLabel(
            self.contenido,
            text="Token Hugging Face (opcional)",
            font=ctk.CTkFont(size=14, weight="bold")
        )
        self.label_token.pack(anchor="w", padx=35, pady=(15, 5))

        self.entry_token = ctk.CTkEntry(
            self.contenido,
            placeholder_text="hf_...",
            show="*"
        )
        self.entry_token.pack(fill="x", padx=35)

        self.info_token = ctk.CTkLabel(
            self.contenido,
            text="Se utiliza para la identificación de hablantes cuando corresponde.",
            font=ctk.CTkFont(size=11),
            text_color="gray"
        )
        self.info_token.pack(anchor="w", padx=35, pady=(3, 10))

        # -----------------------------------------------------
        # PROGRESO GENERAL
        # -----------------------------------------------------

        self.separador = ctk.CTkFrame(
            self.contenido,
            height=2,
            fg_color=("gray75", "gray25")
        )
        self.separador.pack(fill="x", padx=35, pady=(10, 12))

        self.label_progreso = ctk.CTkLabel(
            self.contenido,
            text="Progreso general",
            font=ctk.CTkFont(size=14, weight="bold")
        )
        self.label_progreso.pack(anchor="w", padx=35, pady=(0, 5))

        self.barra = ctk.CTkProgressBar(
            self.contenido,
            height=12
        )
        self.barra.pack(fill="x", padx=35)
        self.barra.set(0)

        self.estado = ctk.CTkLabel(
            self.contenido,
            text="Esperando un video...",
            font=ctk.CTkFont(size=12),
            text_color="gray"
        )
        self.estado.pack(anchor="w", padx=35, pady=(5, 12))

        # -----------------------------------------------------
        # MONITOR DE MODELOS
        # -----------------------------------------------------

        self.titulo_modelos = ctk.CTkLabel(
            self.contenido,
            text="MONITOR DE MODELOS",
            font=ctk.CTkFont(size=16, weight="bold")
        )
        self.titulo_modelos.pack(anchor="w", padx=35, pady=(8, 8))

        self.frame_modelos = ctk.CTkFrame(
            self.contenido,
            corner_radius=10
        )
        self.frame_modelos.pack(
            fill="x",
            padx=35,
            pady=(0, 15)
        )

        self.crear_filas_modelos()

        self.info_monitor = ctk.CTkLabel(
            self.contenido,
            text="El monitor mostrará la actividad de descarga cuando cada modelo sea necesario.",
            font=ctk.CTkFont(size=11),
            text_color="gray",
            wraplength=550,
            justify="left"
        )
        self.info_monitor.pack(
            anchor="w",
            padx=35,
            pady=(0, 15)
        )

        # -----------------------------------------------------
        # PIE FIJO: NUNCA SE DESPLAZA CON EL CONTENIDO
        # -----------------------------------------------------

        self.footer = ctk.CTkFrame(
            self,
            corner_radius=0,
            fg_color=("gray90", "gray14")
        )
        self.footer.grid(
            row=1,
            column=0,
            sticky="ew",
            padx=0,
            pady=0
        )
        self.footer.grid_columnconfigure(0, weight=1)

        self.btn_iniciar = ctk.CTkButton(
            self.footer,
            text="COMENZAR DOBLAJE",
            height=46,
            width=280,
            font=ctk.CTkFont(size=15, weight="bold"),
            command=self.iniciar_doblaje
        )
        self.btn_iniciar.pack(pady=12)

    # ---------------------------------------------------------
    # FILAS DEL MONITOR
    # ---------------------------------------------------------

    def crear_filas_modelos(self):

        self.filas_modelos = {}

        for nombre, descripcion in self.etapas:

            fila = ctk.CTkFrame(
                self.frame_modelos,
                fg_color="transparent"
            )
            fila.pack(
                fill="x",
                padx=12,
                pady=7
            )

            fila.grid_columnconfigure(0, weight=1)

            encabezado = ctk.CTkFrame(
                fila,
                fg_color="transparent"
            )
            encabezado.grid(
                row=0,
                column=0,
                sticky="ew"
            )
            encabezado.grid_columnconfigure(0, weight=1)

            label_nombre = ctk.CTkLabel(
                encabezado,
                text=nombre,
                font=ctk.CTkFont(size=13, weight="bold")
            )
            label_nombre.grid(
                row=0,
                column=0,
                sticky="w"
            )

            label_estado = ctk.CTkLabel(
                encabezado,
                text="Pendiente",
                font=ctk.CTkFont(size=11),
                text_color="gray"
            )
            label_estado.grid(
                row=0,
                column=1,
                sticky="e"
            )

            label_descripcion = ctk.CTkLabel(
                fila,
                text=descripcion,
                font=ctk.CTkFont(size=10),
                text_color="gray"
            )
            label_descripcion.grid(
                row=1,
                column=0,
                sticky="w",
                pady=(2, 4)
            )

            barra = ctk.CTkProgressBar(
                fila,
                height=8
            )
            barra.grid(
                row=2,
                column=0,
                sticky="ew"
            )
            barra.set(0)

            label_descarga = ctk.CTkLabel(
                fila,
                text="Esperando...",
                font=ctk.CTkFont(size=10),
                text_color="gray"
            )
            label_descarga.grid(
                row=3,
                column=0,
                sticky="w",
                pady=(3, 0)
            )

            self.filas_modelos[nombre] = {
                "fila": fila,
                "estado": label_estado,
                "barra": barra,
                "descarga": label_descarga
            }

    # ---------------------------------------------------------
    # SELECCIÓN DE VIDEO
    # ---------------------------------------------------------

    def seleccionar_video(self):

        archivo = filedialog.askopenfilename(
            title="Seleccionar video",
            filetypes=[
                (
                    "Videos",
                    "*.mp4 *.mkv *.avi *.mov *.webm"
                )
            ]
        )

        if not archivo:
            return

        self.archivo_entrada = archivo

        self.entry_video.delete(0, "end")
        self.entry_video.insert(0, archivo)

    # ---------------------------------------------------------
    # INICIAR DOBLAJE
    # ---------------------------------------------------------

    def iniciar_doblaje(self):

        if self.procesando:
            return

        entrada = self.entry_video.get().strip()

        if not entrada or not os.path.isfile(entrada):
            messagebox.showwarning(
                "Video requerido",
                "Seleccioná un archivo de video válido."
            )
            return

        idioma = self.idioma.get()

        salida = filedialog.asksaveasfilename(
            title="Guardar video doblado",
            defaultextension=".mp4",
            initialfile="pelicula_doblada.mp4",
            filetypes=[
                ("Video MP4", "*.mp4")
            ]
        )

        if not salida:
            return

        if os.path.abspath(entrada) == os.path.abspath(salida):
            messagebox.showerror(
                "Ruta incorrecta",
                "El archivo de salida no puede ser el mismo que el original."
            )
            return

        token = self.entry_token.get().strip()

        self.procesando = True
        self.btn_iniciar.configure(
            state="disabled",
            text="PROCESANDO..."
        )

        self.btn_video.configure(state="disabled")

        self.barra.set(0)
        self.estado.configure(
            text="Preparando el motor de doblaje...",
            text_color="white"
        )

        self.reiniciar_monitor()

        hilo = threading.Thread(
            target=self.ejecutar_motor,
            args=(entrada, salida, idioma, token),
            daemon=True
        )
        hilo.start()

    # ---------------------------------------------------------
    # EJECUCIÓN EN SEGUNDO PLANO
    # ---------------------------------------------------------

    def ejecutar_motor(self, entrada, salida, idioma, token):

        try:

            motor = MotorDoblaje(
                hf_token=token,
                callback_progreso=self.notificar_desde_hilo
            )

            motor.procesar(
                entrada,
                salida,
                idioma
            )

            self.after(
                0,
                lambda: self.finalizar_correctamente(salida)
            )

        except Exception as error:

            detalle = traceback.format_exc()

            self.after(
                0,
                lambda e=str(error), d=detalle:
                    self.finalizar_con_error(e, d)
            )

    # ---------------------------------------------------------
    # CALLBACK DEL MOTOR
    # ---------------------------------------------------------

    def notificar_desde_hilo(self, progreso, mensaje):

        self.after(
            0,
            lambda p=progreso, m=mensaje:
                self.actualizar_interfaz(p, m)
        )

    def actualizar_interfaz(self, progreso, mensaje):

        try:
            porcentaje = float(progreso)

            # Admite progreso expresado como 0-1 o 0-100.
            if porcentaje > 1:
                porcentaje /= 100.0

            porcentaje = max(0.0, min(1.0, porcentaje))

            self.barra.set(porcentaje)

        except (TypeError, ValueError):
            pass

        mensaje = str(mensaje)

        self.estado.configure(text=mensaje)

        self.detectar_etapa(mensaje)

    # ---------------------------------------------------------
    # DETECCIÓN DE ETAPA
    # ---------------------------------------------------------

    def detectar_etapa(self, mensaje):

        texto = mensaje.lower()

        if any(p in texto for p in [
            "separando voces",
            "demucs",
            "separar voces"
        ]):
            self.activar_etapa("Demucs")

        elif any(p in texto for p in [
            "whisper",
            "transcrib",
            "cargando whisper"
        ]):
            self.activar_etapa("WhisperX Medium")

        elif any(p in texto for p in [
            "xtts",
            "generando voz",
            "sintetizando",
            "cargando modelo de voz"
        ]):
            self.activar_etapa("XTTS-v2")

        # Información real del monitor de descargas.
        for nombre, _ in self.etapas:

            if nombre.lower() in texto:

                if any(p in texto for p in [
                    "%",
                    "mb",
                    "kb",
                    "descargando",
                    "download",
                    "velocidad"
                ]):
                    self.actualizar_texto_descarga(
                        nombre,
                        mensaje
                    )

    # ---------------------------------------------------------
    # ACTIVACIÓN DE ETAPAS
    # ---------------------------------------------------------

    def activar_etapa(self, nombre):

        if nombre not in self.filas_modelos:
            return

        orden = [
            etapa[0]
            for etapa in self.etapas
        ]

        indice_actual = orden.index(nombre)

        for indice, etapa in enumerate(orden):

            if indice < indice_actual:
                self.marcar_etapa_completada(etapa)

            elif indice == indice_actual:

                if self.etapas_estado[etapa] != "completada":

                    self.etapas_estado[etapa] = "activa"

                    widgets = self.filas_modelos[etapa]

                    widgets["estado"].configure(
                        text="En ejecución",
                        text_color="#3B9EFF"
                    )

                    widgets["barra"].configure(
                        mode="indeterminate"
                    )

                    widgets["barra"].start()

            else:

                if self.etapas_estado[etapa] == "pendiente":

                    self.filas_modelos[etapa]["estado"].configure(
                        text="Pendiente",
                        text_color="gray"
                    )

    # ---------------------------------------------------------
    # DESCARGAS
    # ---------------------------------------------------------

    def actualizar_texto_descarga(self, nombre, mensaje):

        if nombre not in self.filas_modelos:
            return

        widgets = self.filas_modelos[nombre]

        widgets["descarga"].configure(
            text=mensaje
        )

    # ---------------------------------------------------------
    # COMPLETAR ETAPA
    # ---------------------------------------------------------

    def marcar_etapa_completada(self, nombre):

        if nombre not in self.filas_modelos:
            return

        self.etapas_estado[nombre] = "completada"

        widgets = self.filas_modelos[nombre]

        try:
            widgets["barra"].stop()
        except Exception:
            pass

        widgets["barra"].configure(
            mode="determinate"
        )

        widgets["barra"].set(1)

        widgets["estado"].configure(
            text="Completado",
            text_color="#36C275"
        )

        widgets["descarga"].configure(
            text="Modelo preparado"
        )

    # ---------------------------------------------------------
    # REINICIAR MONITOR
    # ---------------------------------------------------------

    def reiniciar_monitor(self):

        for nombre, _ in self.etapas:

            self.etapas_estado[nombre] = "pendiente"

            widgets = self.filas_modelos[nombre]

            try:
                widgets["barra"].stop()
            except Exception:
                pass

            widgets["barra"].configure(
                mode="determinate"
            )

            widgets["barra"].set(0)

            widgets["estado"].configure(
                text="Pendiente",
                text_color="gray"
            )

            widgets["descarga"].configure(
                text="Esperando..."
            )

    # ---------------------------------------------------------
    # FINALIZACIÓN CORRECTA
    # ---------------------------------------------------------

    def finalizar_correctamente(self, salida):

        self.procesando = False

        for nombre, _ in self.etapas:
            self.marcar_etapa_completada(nombre)

        self.barra.set(1)

        self.estado.configure(
            text="Doblaje completado correctamente.",
            text_color="#36C275"
        )

        self.restaurar_botones()

        messagebox.showinfo(
            "Proceso terminado",
            f"El video doblado se guardó en:\n\n{salida}"
        )

    # ---------------------------------------------------------
    # ERROR
    # ---------------------------------------------------------

    def finalizar_con_error(self, error, detalle):

        self.procesando = False

        self.estado.configure(
            text="Se produjo un error durante el doblaje.",
            text_color="#FF5555"
        )

        self.restaurar_botones()

        print(detalle)

        messagebox.showerror(
            "Error durante el doblaje",
            f"{error}\n\nRevisá la consola para ver el detalle completo."
        )

    # ---------------------------------------------------------
    # RESTAURAR INTERFAZ
    # ---------------------------------------------------------

    def restaurar_botones(self):

        self.btn_iniciar.configure(
            state="normal",
            text="COMENZAR DOBLAJE"
        )

        self.btn_video.configure(
            state="normal"
        )


if __name__ == "__main__":

    app = AppDoblaje()
    app.mainloop()
