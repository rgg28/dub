import os
import threading
import traceback
import customtkinter as ctk

from tkinter import filedialog, messagebox
from engine import MotorDoblaje


ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class AppDoblaje(ctk.CTk):

    ETAPAS = [
        ("demucs", "Demucs", "Separación de voces"),
        ("whisper", "WhisperX Medium", "Transcripción y alineación"),
        ("xtts", "XTTS-v2", "Generación de voces")
    ]

    def __init__(self):
        super().__init__()

        self.title("AI Movie Dubber Pro")
        self.geometry("700x680")
        self.resizable(False, False)

        self.ruta_entrada = ""
        self.procesando = False

        self.etapas_ui = {}
        self.etapa_actual = None

        ctk.CTkLabel(
            self,
            text="Doblador de Películas con IA",
            font=("Segoe UI", 23, "bold")
        ).pack(pady=(18, 5))

        ctk.CTkLabel(
            self,
            text="Procesamiento y doblaje automático mediante inteligencia artificial",
            font=("Segoe UI", 11),
            text_color="gray"
        ).pack(pady=(0, 12))

        self.btn_seleccionar = ctk.CTkButton(
            self,
            text="Seleccionar Película / Video",
            command=self.elegir_archivo,
            width=280,
            height=40
        )
        self.btn_seleccionar.pack(pady=6)

        self.lbl_archivo = ctk.CTkLabel(
            self,
            text="Ningún archivo seleccionado",
            text_color="gray",
            wraplength=580
        )
        self.lbl_archivo.pack(pady=4)

        frame_opciones = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )
        frame_opciones.pack(pady=8)

        ctk.CTkLabel(
            frame_opciones,
            text="Idioma destino:"
        ).grid(row=0, column=0, padx=10)

        self.combo_idioma = ctk.CTkOptionMenu(
            frame_opciones,
            values=["es", "en", "pt", "fr", "it"],
            width=120
        )
        self.combo_idioma.set("es")
        self.combo_idioma.grid(row=0, column=1, padx=10)

        self.entry_hf = ctk.CTkEntry(
            self,
            placeholder_text="Token HuggingFace (opcional: identificación de personajes)",
            width=480
        )
        self.entry_hf.pack(pady=7)

        # Progreso general
        ctk.CTkLabel(
            self,
            text="Progreso general",
            font=("Segoe UI", 13, "bold")
        ).pack(pady=(10, 2))

        self.barra = ctk.CTkProgressBar(
            self,
            width=480
        )
        self.barra.set(0)
        self.barra.pack(pady=5)

        self.lbl_estado = ctk.CTkLabel(
            self,
            text="Listo para iniciar",
            font=("Segoe UI", 12)
        )
        self.lbl_estado.pack(pady=5)

        # Monitor de modelos
        self.frame_modelos = ctk.CTkFrame(
            self,
            width=520,
            corner_radius=12
        )
        self.frame_modelos.pack(
            fill="x",
            padx=55,
            pady=(10, 8)
        )

        ctk.CTkLabel(
            self.frame_modelos,
            text="Monitor de modelos IA",
            font=("Segoe UI", 15, "bold")
        ).pack(pady=(12, 8))

        for clave, nombre, descripcion in self.ETAPAS:

            fila = ctk.CTkFrame(
                self.frame_modelos,
                fg_color="transparent"
            )
            fila.pack(
                fill="x",
                padx=15,
                pady=5
            )

            columna = ctk.CTkFrame(
                fila,
                fg_color="transparent"
            )
            columna.pack(
                side="left",
                fill="x",
                expand=True
            )

            titulo = ctk.CTkLabel(
                columna,
                text=nombre,
                font=("Segoe UI", 12, "bold"),
                anchor="w"
            )
            titulo.pack(anchor="w")

            detalle = ctk.CTkLabel(
                columna,
                text=descripcion,
                font=("Segoe UI", 10),
                text_color="gray",
                anchor="w"
            )
            detalle.pack(anchor="w")

            estado = ctk.CTkLabel(
                fila,
                text="Pendiente",
                width=145,
                text_color="gray",
                font=("Segoe UI", 10)
            )
            estado.pack(side="right", padx=5)

            indicador = ctk.CTkProgressBar(
                self.frame_modelos,
                height=5,
                mode="indeterminate"
            )
            indicador.pack(
                fill="x",
                padx=15,
                pady=(0, 5)
            )
            indicador.stop()
            indicador.set(0)

            self.etapas_ui[clave] = {
                "estado": estado,
                "indicador": indicador
            }

        ctk.CTkLabel(
            self.frame_modelos,
            text="El porcentaje de descarga aparecerá cuando el motor proporcione datos reales.",
            font=("Segoe UI", 9),
            text_color="gray",
            wraplength=480
        ).pack(pady=(5, 10))

        self.btn_iniciar = ctk.CTkButton(
            self,
            text="Comenzar Doblaje",
            command=self.iniciar_proceso,
            fg_color="#1f8b4c",
            hover_color="#145a32",
            width=280,
            height=45
        )
        self.btn_iniciar.pack(pady=10)

        self.protocol(
            "WM_DELETE_WINDOW",
            self.cerrar_programa
        )

    # ---------------------------------------------------------
    # Selección de archivo
    # ---------------------------------------------------------

    def elegir_archivo(self):

        archivo = filedialog.askopenfilename(
            filetypes=[
                (
                    "Videos",
                    "*.mp4 *.mkv *.avi *.mov *.webm"
                )
            ]
        )

        if archivo:
            self.ruta_entrada = archivo

            self.lbl_archivo.configure(
                text=os.path.basename(archivo),
                text_color="white"
            )

    # ---------------------------------------------------------
    # Monitor de modelos
    # ---------------------------------------------------------

    def reiniciar_monitor(self):

        self.etapa_actual = None

        for clave in self.etapas_ui:

            elemento = self.etapas_ui[clave]

            elemento["indicador"].stop()
            elemento["indicador"].set(0)

            elemento["estado"].configure(
                text="Pendiente",
                text_color="gray"
            )

    def activar_etapa(self, clave):

        orden = ["demucs", "whisper", "xtts"]

        if clave not in orden:
            return

        indice_actual = orden.index(clave)

        # Marcar etapas anteriores como completadas
        for anterior in orden[:indice_actual]:

            elemento = self.etapas_ui[anterior]

            elemento["indicador"].stop()
            elemento["indicador"].set(1)

            elemento["estado"].configure(
                text="Completado",
                text_color="#35c978"
            )

        elemento = self.etapas_ui[clave]

        elemento["estado"].configure(
            text="Inicializando / descargando...",
            text_color="#e5b94b"
        )

        elemento["indicador"].start()

        self.etapa_actual = clave

    def completar_monitor(self):

        for clave in self.etapas_ui:

            elemento = self.etapas_ui[clave]

            elemento["indicador"].stop()
            elemento["indicador"].set(1)

            elemento["estado"].configure(
                text="Completado",
                text_color="#35c978"
            )

    def detener_monitor(self):

        for clave in self.etapas_ui:

            elemento = self.etapas_ui[clave]

            elemento["indicador"].stop()

            if clave == self.etapa_actual:
                elemento["estado"].configure(
                    text="Interrumpido",
                    text_color="#e05b5b"
                )

    def detectar_etapa(self, texto):

        texto = str(texto).lower()

        if any(palabra in texto for palabra in [
            "demucs",
            "separando voces",
            "separar voces",
            "separación de voces"
        ]):
            return "demucs"

        if any(palabra in texto for palabra in [
            "whisper",
            "transcrib",
            "alineando",
            "alignment"
        ]):
            return "whisper"

        if any(palabra in texto for palabra in [
            "xtts",
            "tts",
            "generando voz",
            "sintetizando"
        ]):
            return "xtts"

        return None

    # ---------------------------------------------------------
    # Comunicación con el motor
    # ---------------------------------------------------------

    def actualizar_ui(self, porcentaje, texto):

        porcentaje = max(0, min(1, porcentaje))

        self.barra.set(porcentaje)
        self.lbl_estado.configure(text=str(texto))

        etapa = self.detectar_etapa(texto)

        if etapa and etapa != self.etapa_actual:
            self.activar_etapa(etapa)

    def notificar_desde_hilo(self, porcentaje, texto):

        try:
            self.after(
                0,
                lambda: self.actualizar_ui(
                    porcentaje,
                    texto
                )
            )
        except Exception:
            pass

    # ---------------------------------------------------------
    # Inicio del doblaje
    # ---------------------------------------------------------

    def iniciar_proceso(self):

        if self.procesando:
            return

        if not self.ruta_entrada:
            messagebox.showwarning(
                "Aviso",
                "Selecciona un video primero."
            )
            return

        ruta_salida = filedialog.asksaveasfilename(
            defaultextension=".mp4",
            filetypes=[
                ("Video MP4", "*.mp4")
            ],
            initialfile="pelicula_doblada.mp4"
        )

        if not ruta_salida:
            return

        if os.path.abspath(ruta_salida) == os.path.abspath(
            self.ruta_entrada
        ):
            messagebox.showerror(
                "Error",
                "El archivo de salida no puede ser el mismo que el original."
            )
            return

        self.procesando = True

        self.btn_iniciar.configure(state="disabled")
        self.btn_seleccionar.configure(state="disabled")

        self.barra.set(0)
        self.reiniciar_monitor()

        self.lbl_estado.configure(
            text="Preparando el motor de doblaje..."
        )

        entrada = self.ruta_entrada
        salida = ruta_salida
        idioma = self.combo_idioma.get()
        token = self.entry_hf.get()

        hilo = threading.Thread(
            target=self.ejecutar_motor,
            args=(entrada, salida, idioma, token),
            daemon=True
        )

        hilo.start()

    # ---------------------------------------------------------
    # Ejecución del motor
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
                lambda: self.proceso_completado(salida)
            )

        except Exception as error:

            detalle = traceback.format_exc()

            try:
                with open(
                    "error_doblador.log",
                    "w",
                    encoding="utf-8"
                ) as archivo:
                    archivo.write(detalle)

            except Exception:
                pass

            mensaje = str(error)

            self.after(
                0,
                lambda: self.proceso_fallido(mensaje)
            )

    # ---------------------------------------------------------
    # Finalización
    # ---------------------------------------------------------

    def proceso_completado(self, salida):

        self.procesando = False

        self.btn_iniciar.configure(state="normal")
        self.btn_seleccionar.configure(state="normal")

        self.barra.set(1)

        self.completar_monitor()

        self.lbl_estado.configure(
            text="Doblaje completado."
        )

        messagebox.showinfo(
            "Completado",
            "El video doblado se guardó correctamente en:\n\n"
            + salida
        )

    def proceso_fallido(self, mensaje):

        self.procesando = False

        self.btn_iniciar.configure(state="normal")
        self.btn_seleccionar.configure(state="normal")

        self.detener_monitor()

        self.lbl_estado.configure(
            text="El doblaje no pudo completarse."
        )

        messagebox.showerror(
            "Error de doblaje",
            "Ocurrió un problema durante el procesamiento:\n\n"
            + mensaje
            + "\n\nConsulta error_doblador.log para ver los detalles."
        )

    # ---------------------------------------------------------
    # Cierre
    # ---------------------------------------------------------

    def cerrar_programa(self):

        if self.procesando:

            messagebox.showwarning(
                "Procesamiento activo",
                "El doblaje todavía está en ejecución. "
                "Espera a que termine antes de cerrar el programa."
            )
            return

        self.destroy()


if __name__ == "__main__":

    app = AppDoblaje()
    app.mainloop()
