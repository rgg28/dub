import os
import threading
import traceback
import customtkinter as ctk

from tkinter import filedialog, messagebox
from engine import MotorDoblaje


ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class AppDoblaje(ctk.CTk):

    def __init__(self):
        super().__init__()

        self.title("AI Movie Dubber Pro")
        self.geometry("620x450")
        self.resizable(False, False)

        self.ruta_entrada = ""
        self.procesando = False

        ctk.CTkLabel(
            self,
            text="Doblador de Películas con IA",
            font=("Segoe UI", 22, "bold")
        ).pack(pady=(20, 10))

        self.btn_seleccionar = ctk.CTkButton(
            self,
            text="Seleccionar Película / Video",
            command=self.elegir_archivo,
            width=260,
            height=40
        )
        self.btn_seleccionar.pack(pady=8)

        self.lbl_archivo = ctk.CTkLabel(
            self,
            text="Ningún archivo seleccionado",
            text_color="gray"
        )
        self.lbl_archivo.pack(pady=4)

        frame_opciones = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )
        frame_opciones.pack(pady=10)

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
            placeholder_text=(
                "Token HuggingFace (opcional: identificación de personajes)"
            ),
            width=450
        )
        self.entry_hf.pack(pady=8)

        self.barra = ctk.CTkProgressBar(
            self,
            width=460
        )
        self.barra.set(0)
        self.barra.pack(pady=(18, 5))

        self.lbl_estado = ctk.CTkLabel(
            self,
            text="Listo para iniciar"
        )
        self.lbl_estado.pack(pady=5)

        self.btn_iniciar = ctk.CTkButton(
            self,
            text="Comenzar Doblaje",
            command=self.iniciar_proceso,
            fg_color="#1f8b4c",
            hover_color="#145a32",
            width=260,
            height=45
        )
        self.btn_iniciar.pack(pady=15)

        self.protocol("WM_DELETE_WINDOW", self.cerrar_programa)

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

    def actualizar_ui(self, porcentaje, texto):
        """
        Este método siempre se ejecuta en el hilo principal de Tkinter.
        """
        self.barra.set(max(0, min(1, porcentaje)))
        self.lbl_estado.configure(text=texto)

    def notificar_desde_hilo(self, porcentaje, texto):
        """
        Permite que el motor informe progreso desde el hilo secundario.
        """
        try:
            self.after(
                0,
                lambda: self.actualizar_ui(porcentaje, texto)
            )
        except Exception:
            pass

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

    def proceso_completado(self, salida):
        self.procesando = False

        self.btn_iniciar.configure(state="normal")
        self.btn_seleccionar.configure(state="normal")

        self.barra.set(1)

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

        self.lbl_estado.configure(
            text="El doblaje no pudo completarse."
        )

        messagebox.showerror(
            "Error de doblaje",
            "Ocurrió un problema durante el procesamiento:\n\n"
            + mensaje
            + "\n\nConsulta error_doblador.log para ver los detalles."
        )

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
