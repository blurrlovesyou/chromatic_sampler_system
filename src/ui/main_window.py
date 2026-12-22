import logging
import customtkinter as ctk
from tkinter import messagebox
from .analyzer_tab import AnalyzerTab
from .visualizer_tab import VisualizerTab
from .player_tab import PlayerTab
from .audio_engine import AudioEngine
from .spectrogram_panel import SpectrogramPanel
from .. import theme #to adjust colors and fonts check theme.py

log = logging.getLogger(__name__)

#this is the main window that contains our three modules]
## and now also has the spectogram_panel.ppy on the bottom ;)
class MainWindow(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.closing = False
        self.title("Chromatic Sampler System")
        self.geometry("1200x900") #should be good on any screen
        self.minsize(1000, 700)
        self.configure(fg_color=theme.BG_COLOR)
        ctk.set_appearance_mode("Light")
        ctk.set_default_color_theme("blue")
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

        #audio engine goes first, the tabs grab it through winfo_toplevel().audio
        try:
            self.audio = AudioEngine()
        except Exception as error:
            log.exception("fix yo shit")
            messagebox.showerror(
                "audio output error",
                "it couldnt open your audio device, so the sampler cant start\n\n"
                "make sure your speakers or headphones are connected and  "
                f"sounddevice is installed properly \n\ndetails: {str(error).lower()}",
                parent=self,
            )
            self.destroy()
            raise

        try:
            self.build_layout()
        except Exception:
            log.exception("fix the window build")
            self.on_closing()
            raise

    def build_layout(self):
        #nav on top, current tab in the middle and spectrogram always at the bottom
        self.grid_rowconfigure(1, weight=1, minsize=200)
        self.grid_rowconfigure(2, minsize=285)
        self.grid_columnconfigure(0, weight=1)

        nav = ctk.CTkFrame(self, fg_color=theme.PANEL_BG, corner_radius=0, height=45,
                           border_width=1, border_color=theme.BORDER_COLOR)
        nav.grid(row=0, column=0, sticky="ew")
        ctk.CTkLabel(nav, text="Chromatic Sampler", text_color=theme.TEXT_COLOR,
                     font=ctk.CTkFont(theme.FONT_FAMILY_HEADER, 16, "bold")
                     ).pack(side="left", padx=15, pady=8)

        content = ctk.CTkFrame(self, fg_color=theme.BG_COLOR, corner_radius=0)
        content.grid(row=1, column=0, sticky="nsew")
        self.analyzer_frame = AnalyzerTab(content)
        self.visualizer_frame = VisualizerTab(content)
        self.player_frame = PlayerTab(content)

        self.spectrogram = SpectrogramPanel(self, self.audio)
        self.spectrogram.grid(row=2, column=0, sticky="nsew", padx=10, pady=(0, 10))
        self.spectrogram.grid_propagate(False)  # stops it from resizing itself

        style = dict(corner_radius=0, height=30, border_width=1, border_color=theme.BORDER_COLOR,
                     fg_color=theme.BG_COLOR, hover_color=theme.HOVER_BG, text_color=theme.TEXT_COLOR,
                     font=ctk.CTkFont(theme.FONT_FAMILY_BODY, 11))
        self.buttons = {}
        for text, tab in (("DB Analyzer", self.analyzer_frame),
                          ("Snippet Spectra", self.visualizer_frame),
                          ("Piano Roll", self.player_frame)):
            self.buttons[tab] = ctk.CTkButton(nav, text=text, command=lambda t=tab: self.show(t), **style)
            self.buttons[tab].pack(side="left", padx=5, pady=8)
        self.show(self.analyzer_frame)

    def show(self, selected):
        if selected is self.visualizer_frame:
            selected.refresh_table()
        for tab, button in self.buttons.items():
            tab.pack_forget()
            button.configure(fg_color=theme.HOVER_BG if tab is selected else theme.BG_COLOR)
        selected.pack(fill="both", expand=True, padx=10, pady=10)

    def on_closing(self):
        if self.closing:
            return
        self.closing = True

        #order matters!!!!!!!
        for name, method, problem in (
            ("analyzer_frame", "stop_audio", "error1"),
            ("visualizer_frame", "stop_audio", "err2"),
            ("player_frame", "stop_audio", "err3"),
            ("spectrogram", "close", "err4"),
            ("audio", "close", "err5"),
        ):
            action = getattr(getattr(self, name, None), method, None)
            if action:
                try:
                    action()
                except Exception:
                    log.exception(problem)
        self.destroy()