import os
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import customtkinter as ctk
import matplotlib
matplotlib.use("TkAgg")

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import matplotlib.pyplot as plt
import numpy as np

from ml_engine import MLEngine
from groq_agent import GroqExpertAgent


# Configuración global de CustomTkinter
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class ModernMLApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Activar alta resolución DPI en Windows
        try:
            from ctypes import windll
            windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass

        self.title("ML Classifier & Sistema Experto • Suite de Machine Learning")
        self.geometry("1420x890")
        self.minsize(1180, 760)

        # Motores de ML y LLM
        self.ml = MLEngine()
        self.groq_agent = GroqExpertAgent()

        # Variables de estado
        self.dataset_path_var = tk.StringVar(value="fisheriris.csv")
        self.alg_choice_var = tk.StringVar(value="id3")
        self.knn_k_var = tk.IntVar(value=5)
        self.tree_criterion_var = tk.StringVar(value="entropy")
        self.kmeans_k_var = tk.IntVar(value=3)
        self.holdout_var = tk.StringVar(value="70-30")
        self.current_model_name_var = tk.StringVar(value="Ninguno (Entrene o cargue un modelo)")
        self.groq_model_var = tk.StringVar(value="openai/gpt-oss-120b")
        self.groq_api_key_var = tk.StringVar(value=self.groq_agent.get_api_key())
        self.dark_mode_var = tk.StringVar(value="Dark")

        # Diccionarios de entradas dinámicas: {col: {"var": StringVar, "slider": CTkSlider, "min": float, "max": float}}
        self.attr_controls = {}

        # Referencias a figuras y canvas
        self.viz_canvas = None
        self.viz_toolbar = None
        self.infer_canvas = None

        # Construcción de la Interfaz
        self._setup_layout()
        self._build_sidebar()
        self._build_views()
        self._build_status_bar()

        # Cargar dataset por defecto
        self._auto_load_default_dataset()

    def _setup_layout(self):
        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)
        self.grid_columnconfigure(0, weight=0)  # Sidebar
        self.grid_columnconfigure(1, weight=1)  # Main View

    # ----------------------------------------------------
    # BARRA LATERAL (SIDEBAR DE NAVEGACIÓN)
    # ----------------------------------------------------
    def _build_sidebar(self):
        self.sidebar = ctk.CTkFrame(self, width=250, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)
        self.sidebar.grid_rowconfigure(7, weight=1)

        # Logotipo / Título
        logo_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        logo_frame.grid(row=0, column=0, padx=20, pady=(24, 15), sticky="w")

        lbl_logo = ctk.CTkLabel(
            logo_frame,
            text="ML Studio",
            font=ctk.CTkFont(family="Segoe UI", size=22, weight="bold"),
            text_color=("#1E293B", "#38BDF8"),
        )
        lbl_logo.pack(anchor="w")

        lbl_sublogo = ctk.CTkLabel(
            logo_frame,
            text="Sistema Experto & Algoritmos",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color=("#64748B", "#94A3B8"),
        )
        lbl_sublogo.pack(anchor="w")

        # Botones de navegación
        self.nav_buttons = {}
        views_meta = [
            ("train", "Modelado & Train", self._show_train_view),
            ("infer", "Inferencia en Vivo", self._show_infer_view),
            ("agent", "Agente Experto IA", self._show_agent_view),
            ("explorer", "Explorador Dataset", self._show_explorer_view),
            ("plots", "Centro de Gráficos", self._show_plots_view),
        ]

        for idx, (v_key, v_label, v_cmd) in enumerate(views_meta, start=1):
            btn = ctk.CTkButton(
                self.sidebar,
                text=v_label,
                font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
                height=42,
                corner_radius=8,
                anchor="w",
                fg_color="transparent",
                text_color=("#334155", "#E2E8F0"),
                hover_color=("#E2E8F0", "#1E293B"),
                command=v_cmd,
            )
            btn.grid(row=idx, column=0, padx=14, pady=4, sticky="ew")
            self.nav_buttons[v_key] = btn

        # Badge de estado del Modelo Activo
        model_pill_frame = ctk.CTkFrame(self.sidebar, fg_color=("#E2E8F0", "#1E293B"), corner_radius=10)
        model_pill_frame.grid(row=8, column=0, padx=14, pady=10, sticky="ew")

        ctk.CTkLabel(
            model_pill_frame,
            text="MODELO ACTIVO",
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
            text_color=("#64748B", "#94A3B8"),
        ).pack(anchor="w", padx=12, pady=(8, 0))

        self.lbl_sidebar_model = ctk.CTkLabel(
            model_pill_frame,
            textvariable=self.current_model_name_var,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            text_color=("#2563EB", "#60A5FA"),
            wraplength=210,
            justify="left",
        )
        self.lbl_sidebar_model.pack(anchor="w", padx=12, pady=(2, 8))

        # Control de Tema Oscuro / Claro
        theme_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        theme_frame.grid(row=9, column=0, padx=14, pady=(0, 20), sticky="ew")

        ctk.CTkLabel(
            theme_frame,
            text="Tema Visual:",
            font=ctk.CTkFont(family="Segoe UI", size=11),
            text_color=("#64748B", "#94A3B8"),
        ).pack(side="left", padx=5)

        self.switch_theme = ctk.CTkOptionMenu(
            theme_frame,
            values=["Dark", "Light"],
            variable=self.dark_mode_var,
            command=self._change_appearance_mode,
            width=90,
            height=28,
            font=ctk.CTkFont(family="Segoe UI", size=11),
        )
        self.switch_theme.pack(side="right", padx=5)

    # ----------------------------------------------------
    # VISTAS PRINCIPALES
    # ----------------------------------------------------
    def _build_views(self):
        self.view_container = ctk.CTkFrame(self, fg_color="transparent")
        self.view_container.grid(row=0, column=1, sticky="nsew", padx=18, pady=16)
        self.view_container.grid_rowconfigure(0, weight=1)
        self.view_container.grid_columnconfigure(0, weight=1)

        self.views = {
            "train": self._create_train_view(),
            "infer": self._create_infer_view(),
            "agent": self._create_agent_view(),
            "explorer": self._create_explorer_view(),
            "plots": self._create_plots_view(),
        }

        self._show_view("train")

    def _show_view(self, key):
        for v_k, v_widget in self.views.items():
            if v_k == key:
                v_widget.grid(row=0, column=0, sticky="nsew")
                self.nav_buttons[v_k].configure(
                    fg_color=("#2563EB", "#2563EB"),
                    text_color="#FFFFFF"
                )
            else:
                v_widget.grid_forget()
                self.nav_buttons[v_k].configure(
                    fg_color="transparent",
                    text_color=("#334155", "#E2E8F0")
                )

    def _show_train_view(self):
        self._show_view("train")

    def _show_infer_view(self):
        self._show_view("infer")
        self._update_infer_scatter_plot()

    def _show_agent_view(self):
        self._show_view("agent")

    def _show_explorer_view(self):
        self._show_view("explorer")
        self._refresh_explorer_data()

    def _show_plots_view(self):
        self._show_view("plots")
        self._render_active_visualization()

    # ====================================================
    # 1. VISTA: MODELADO & TRAIN
    # ====================================================
    def _create_train_view(self):
        view = ctk.CTkScrollableFrame(self.view_container, fg_color="transparent")
        view.grid_columnconfigure(0, weight=1)

        # Header de la vista
        hdr = ctk.CTkFrame(view, fg_color="transparent")
        hdr.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        ctk.CTkLabel(
            hdr,
            text="Entrenamiento & Evaluación de Modelos",
            font=ctk.CTkFont(family="Segoe UI", size=20, weight="bold"),
        ).pack(anchor="w")
        ctk.CTkLabel(
            hdr,
            text="Configure datasets, hiperparámetros de ID3, K-NN o K-Means, y evalúe las métricas globales.",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color=("#64748B", "#94A3B8"),
        ).pack(anchor="w")

        # --- Card 1: Dataset Selector ---
        card_ds = ctk.CTkFrame(view, corner_radius=12, fg_color=("#FFFFFF", "#1E293B"))
        card_ds.grid(row=1, column=0, sticky="ew", pady=8)
        card_ds.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            card_ds,
            text="Dataset de Entrada",
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
        ).grid(row=0, column=0, columnspan=4, padx=16, pady=(14, 8), sticky="w")

        ctk.CTkLabel(card_ds, text="Ruta CSV:", font=ctk.CTkFont(family="Segoe UI", size=12)).grid(row=1, column=0, padx=(16, 8), pady=6, sticky="w")
        entry_ds = ctk.CTkEntry(card_ds, textvariable=self.dataset_path_var, height=36, font=ctk.CTkFont(family="Segoe UI", size=12))
        entry_ds.grid(row=1, column=1, padx=6, pady=6, sticky="ew")

        btn_browse = ctk.CTkButton(card_ds, text="Examinar...", width=100, height=36, fg_color=("#64748B", "#334155"), hover_color=("#475569", "#475569"), command=self._browse_dataset)
        btn_browse.grid(row=1, column=2, padx=6, pady=6)

        btn_load = ctk.CTkButton(card_ds, text="Cargar Dataset", width=120, height=36, fg_color=("#0D9488", "#0D9488"), hover_color=("#0F766E", "#0F766E"), command=self._load_dataset_action)
        btn_load.grid(row=1, column=3, padx=(6, 16), pady=6)

        self.lbl_dataset_pill = ctk.CTkLabel(
            card_ds,
            text="Dataset: Ninguno cargado",
            font=ctk.CTkFont(family="Segoe UI", size=11),
            text_color=("#64748B", "#94A3B8"),
        )
        self.lbl_dataset_pill.grid(row=2, column=0, columnspan=4, padx=16, pady=(2, 12), sticky="w")

        # --- Card 2: Algoritmo & Parámetros ---
        card_alg = ctk.CTkFrame(view, corner_radius=12, fg_color=("#FFFFFF", "#1E293B"))
        card_alg.grid(row=2, column=0, sticky="ew", pady=8)
        card_alg.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            card_alg,
            text="Configuración del Algoritmo de Aprendizaje",
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
        ).grid(row=0, column=0, columnspan=3, padx=16, pady=(14, 10), sticky="w")

        # Fila 1: Algoritmo
        ctk.CTkLabel(card_alg, text="Algoritmo:", font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold")).grid(row=1, column=0, padx=16, pady=6, sticky="w")
        self.seg_alg = ctk.CTkSegmentedButton(
            card_alg,
            values=["id3", "k-nn", "kmeans"],
            variable=self.alg_choice_var,
            command=self._on_alg_selection_changed,
            height=34,
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
        )
        self.seg_alg.grid(row=1, column=1, columnspan=2, padx=16, pady=6, sticky="w")

        # Fila 2: Parámetros condicionales
        self.frame_alg_params = ctk.CTkFrame(card_alg, fg_color="transparent")
        self.frame_alg_params.grid(row=2, column=0, columnspan=3, padx=16, pady=6, sticky="ew")
        self._render_alg_parameters_controls()

        # Fila 3: Hold-Out Split
        self.frame_holdout = ctk.CTkFrame(card_alg, fg_color="transparent")
        self.frame_holdout.grid(row=3, column=0, columnspan=3, padx=16, pady=6, sticky="ew")

        ctk.CTkLabel(self.frame_holdout, text="Hold-out Split (Train-Test):", font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold")).pack(side="left", padx=(0, 12))
        self.seg_split = ctk.CTkSegmentedButton(
            self.frame_holdout,
            values=["70-30", "80-20", "90-10"],
            variable=self.holdout_var,
            height=30,
        )
        self.seg_split.pack(side="left")

        # Botón Entrenar
        btn_train = ctk.CTkButton(
            card_alg,
            text="Entrenar y Evaluar Modelo",
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            height=42,
            fg_color=("#2563EB", "#2563EB"),
            hover_color=("#1D4ED8", "#1D4ED8"),
            command=self._train_model_action,
        )
        btn_train.grid(row=4, column=0, columnspan=3, padx=16, pady=(14, 16), sticky="ew")

        # --- Card 3: Dashboard de Métricas ---
        card_metrics = ctk.CTkFrame(view, corner_radius=12, fg_color=("#FFFFFF", "#1E293B"))
        card_metrics.grid(row=3, column=0, sticky="ew", pady=8)
        card_metrics.grid_columnconfigure((0, 1, 2, 3), weight=1)

        ctk.CTkLabel(
            card_metrics,
            text="Resultados & Métricas de Evaluación",
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
        ).grid(row=0, column=0, columnspan=4, padx=16, pady=(14, 10), sticky="w")

        # KPI 1: Accuracy
        kpi_acc = ctk.CTkFrame(card_metrics, fg_color=("#EFF6FF", "#0F172A"), corner_radius=8, border_width=1, border_color=("#BFDBFE", "#1E3A8A"))
        kpi_acc.grid(row=1, column=0, padx=8, pady=6, sticky="ew")
        ctk.CTkLabel(kpi_acc, text="Precisión Global", font=ctk.CTkFont(size=11), text_color=("#1E40AF", "#60A5FA")).pack(pady=(8, 0))
        self.lbl_kpi_acc = ctk.CTkLabel(kpi_acc, text="-- %", font=ctk.CTkFont(family="Segoe UI", size=22, weight="bold"), text_color=("#2563EB", "#38BDF8"))
        self.lbl_kpi_acc.pack(pady=(2, 8))

        # KPI 2: F1-Score / Recall
        kpi_f1 = ctk.CTkFrame(card_metrics, fg_color=("#F0FDF4", "#0F172A"), corner_radius=8, border_width=1, border_color=("#BBF7D0", "#14532D"))
        kpi_f1.grid(row=1, column=1, padx=8, pady=6, sticky="ew")
        ctk.CTkLabel(kpi_f1, text="F1-Score / Recall", font=ctk.CTkFont(size=11), text_color=("#166534", "#4ADE80")).pack(pady=(8, 0))
        self.lbl_kpi_f1 = ctk.CTkLabel(kpi_f1, text="-- / --", font=ctk.CTkFont(family="Segoe UI", size=18, weight="bold"), text_color=("#16A34A", "#22C55E"))
        self.lbl_kpi_f1.pack(pady=(4, 8))

        # KPI 3: Muestras Train/Test
        kpi_samples = ctk.CTkFrame(card_metrics, fg_color=("#FAF5FF", "#0F172A"), corner_radius=8, border_width=1, border_color=("#E9D5FF", "#581C87"))
        kpi_samples.grid(row=1, column=2, padx=8, pady=6, sticky="ew")
        ctk.CTkLabel(kpi_samples, text="Train / Test", font=ctk.CTkFont(size=11), text_color=("#6B21A8", "#C084FC")).pack(pady=(8, 0))
        self.lbl_kpi_samples = ctk.CTkLabel(kpi_samples, text="-- / --", font=ctk.CTkFont(family="Segoe UI", size=18, weight="bold"), text_color=("#7C3AED", "#A855F7"))
        self.lbl_kpi_samples.pack(pady=(4, 8))

        # KPI 4: Clases / Inercia
        kpi_extra = ctk.CTkFrame(card_metrics, fg_color=("#FFFBEB", "#0F172A"), corner_radius=8, border_width=1, border_color=("#FDE68A", "#78350F"))
        kpi_extra.grid(row=1, column=3, padx=8, pady=6, sticky="ew")
        self.lbl_kpi_extra_title = ctk.CTkLabel(kpi_extra, text="Clases", font=ctk.CTkFont(size=11), text_color=("#92400E", "#FCD34D"))
        self.lbl_kpi_extra_title.pack(pady=(8, 0))
        self.lbl_kpi_extra = ctk.CTkLabel(kpi_extra, text="--", font=ctk.CTkFont(family="Segoe UI", size=18, weight="bold"), text_color=("#D97706", "#F59E0B"))
        self.lbl_kpi_extra.pack(pady=(4, 8))

        # Botones de Guardar / Cargar Modelo
        actions_row = ctk.CTkFrame(card_metrics, fg_color="transparent")
        actions_row.grid(row=2, column=0, columnspan=4, padx=8, pady=(10, 14), sticky="ew")

        btn_save = ctk.CTkButton(
            actions_row,
            text="Guardar Modelo Entrenado (.joblib)",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            fg_color=("#64748B", "#334155"),
            hover_color=("#475569", "#475569"),
            command=self._save_model_action,
        )
        btn_save.pack(side="left", fill="x", expand=True, padx=4)

        btn_load_m = ctk.CTkButton(
            actions_row,
            text="Cargar Modelo Guardado (.joblib)",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            fg_color=("#64748B", "#334155"),
            hover_color=("#475569", "#475569"),
            command=self._load_joblib_action,
        )
        btn_load_m.pack(side="right", fill="x", expand=True, padx=4)

        return view

    def _render_alg_parameters_controls(self):
        for w in self.frame_alg_params.winfo_children():
            w.destroy()

        alg = self.alg_choice_var.get()

        if alg == "id3":
            ctk.CTkLabel(self.frame_alg_params, text="Criterio de División:", font=ctk.CTkFont(family="Segoe UI", size=12)).pack(side="left", padx=(0, 6))
            ctk.CTkOptionMenu(
                self.frame_alg_params,
                values=["entropy", "gini"],
                variable=self.tree_criterion_var,
                width=110,
                height=30,
            ).pack(side="left", padx=4)

            ctk.CTkLabel(self.frame_alg_params, text="(ID3 utiliza Entropía por Ganancia de Información)", font=ctk.CTkFont(size=11), text_color=("#64748B", "#94A3B8")).pack(side="left", padx=10)

        elif alg == "k-nn":
            ctk.CTkLabel(self.frame_alg_params, text="Número de Vecinos (k):", font=ctk.CTkFont(family="Segoe UI", size=12)).pack(side="left", padx=(0, 6))
            lbl_k_val = ctk.CTkLabel(self.frame_alg_params, text=f"{self.knn_k_var.get()}", font=ctk.CTkFont(weight="bold"), width=24)

            def _on_k_slider(val):
                k_int = int(round(val))
                self.knn_k_var.set(k_int)
                lbl_k_val.configure(text=str(k_int))

            slider_k = ctk.CTkSlider(
                self.frame_alg_params,
                from_=1,
                to=25,
                number_of_steps=24,
                command=_on_k_slider,
                width=160,
            )
            slider_k.set(self.knn_k_var.get())
            slider_k.pack(side="left", padx=4)
            lbl_k_val.pack(side="left", padx=4)

        elif alg == "kmeans":
            ctk.CTkLabel(self.frame_alg_params, text="Clusters (k):", font=ctk.CTkFont(family="Segoe UI", size=12)).pack(side="left", padx=(0, 6))
            lbl_km_val = ctk.CTkLabel(self.frame_alg_params, text=f"{self.kmeans_k_var.get()}", font=ctk.CTkFont(weight="bold"), width=24)

            def _on_km_slider(val):
                k_int = int(round(val))
                self.kmeans_k_var.set(k_int)
                lbl_km_val.configure(text=str(k_int))

            slider_km = ctk.CTkSlider(
                self.frame_alg_params,
                from_=2,
                to=8,
                number_of_steps=6,
                command=_on_km_slider,
                width=140,
            )
            slider_km.set(self.kmeans_k_var.get())
            slider_km.pack(side="left", padx=4)
            lbl_km_val.pack(side="left", padx=4)

            btn_auto_elbow = ctk.CTkButton(
                self.frame_alg_params,
                text="Calcular Codo Óptimo",
                height=28,
                font=ctk.CTkFont(size=11),
                fg_color=("#8B5CF6", "#7C3AED"),
                hover_color=("#6D28D9", "#6D28D9"),
                command=self._calc_elbow_action,
            )
            btn_auto_elbow.pack(side="left", padx=10)

    def _on_alg_selection_changed(self, val):
        self._render_alg_parameters_controls()

    # ====================================================
    # 2. VISTA: INFERENCIA & DIAGNÓSTICO EN VIVO
    # ====================================================
    def _create_infer_view(self):
        view = ctk.CTkFrame(self.view_container, fg_color="transparent")
        view.grid_columnconfigure(0, weight=1)
        view.grid_columnconfigure(1, weight=1)
        view.grid_rowconfigure(1, weight=1)

        # Header
        hdr = ctk.CTkFrame(view, fg_color="transparent")
        hdr.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 12))
        ctk.CTkLabel(
            hdr,
            text="Inferencia en Vivo & Diagnóstico Experto",
            font=ctk.CTkFont(family="Segoe UI", size=20, weight="bold"),
        ).pack(anchor="w")
        ctk.CTkLabel(
            hdr,
            text="Ajuste los atributos de la muestra en tiempo real con los sliders e inputs numéricos para obtener la predicción instantánea.",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color=("#64748B", "#94A3B8"),
        ).pack(anchor="w")

        # --- Columna Izquierda: Entradas de Atributos ---
        col_left = ctk.CTkScrollableFrame(view, corner_radius=12, fg_color=("#FFFFFF", "#1E293B"))
        col_left.grid(row=1, column=0, sticky="nsew", padx=(0, 10), pady=0)
        col_left.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            col_left,
            text="Atributos de Entrada de la Muestra",
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
        ).pack(anchor="w", padx=14, pady=(12, 6))

        # Presets rápidos
        presets_box = ctk.CTkFrame(col_left, fg_color=("#F1F5F9", "#0F172A"), corner_radius=8)
        presets_box.pack(fill="x", padx=14, pady=6)

        ctk.CTkLabel(
            presets_box,
            text="Presets de Especies (Iris):",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            text_color=("#64748B", "#94A3B8"),
        ).pack(anchor="w", padx=10, pady=(6, 4))

        row_p = ctk.CTkFrame(presets_box, fg_color="transparent")
        row_p.pack(fill="x", padx=6, pady=(0, 6))

        ctk.CTkButton(row_p, text="Setosa", width=70, height=28, font=ctk.CTkFont(size=11), fg_color=("#3B82F6", "#2563EB"), command=lambda: self._set_sample_values([5.1, 3.5, 1.4, 0.2])).pack(side="left", padx=3)
        ctk.CTkButton(row_p, text="Versicolor", width=85, height=28, font=ctk.CTkFont(size=11), fg_color=("#10B981", "#059669"), command=lambda: self._set_sample_values([6.0, 2.7, 4.5, 1.5])).pack(side="left", padx=3)
        ctk.CTkButton(row_p, text="Virginica", width=80, height=28, font=ctk.CTkFont(size=11), fg_color=("#8B5CF6", "#7C3AED"), command=lambda: self._set_sample_values([6.9, 3.1, 5.4, 2.1])).pack(side="left", padx=3)
        ctk.CTkButton(row_p, text="Random", width=75, height=28, font=ctk.CTkFont(size=11), fg_color=("#64748B", "#475569"), command=self._set_random_sample).pack(side="left", padx=3)

        # Contenedor dinámico de sliders/entradas
        self.attr_inputs_frame = ctk.CTkFrame(col_left, fg_color="transparent")
        self.attr_inputs_frame.pack(fill="both", expand=True, padx=14, pady=8)

        # Botón Clasificar
        btn_classify = ctk.CTkButton(
            col_left,
            text="Diagnosticar / Clasificar Muestra",
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            height=44,
            fg_color=("#16A34A", "#16A34A"),
            hover_color=("#15803D", "#15803D"),
            command=self._classify_action,
        )
        btn_classify.pack(fill="x", padx=14, pady=(10, 14))

        # --- Columna Derecha: Resultado & Probabilidades & Gráfico ---
        col_right = ctk.CTkFrame(view, corner_radius=12, fg_color=("#FFFFFF", "#1E293B"))
        col_right.grid(row=1, column=1, sticky="nsew", padx=(10, 0), pady=0)
        col_right.grid_columnconfigure(0, weight=1)
        col_right.grid_rowconfigure(2, weight=1)

        # Tarjeta de Resultado Principal
        self.card_result_badge = ctk.CTkFrame(col_right, fg_color=("#F0FDF4", "#064E3B"), corner_radius=10, border_width=1, border_color=("#86EFAC", "#059669"))
        self.card_result_badge.grid(row=0, column=0, sticky="ew", padx=14, pady=(14, 8))

        ctk.CTkLabel(
            self.card_result_badge,
            text="DIAGNÓSTICO / CLASE DETECTADA",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            text_color=("#166534", "#A7F3D0"),
        ).pack(anchor="w", padx=14, pady=(10, 0))

        self.lbl_result_pred = ctk.CTkLabel(
            self.card_result_badge,
            text="[ Presione Diagnosticar ]",
            font=ctk.CTkFont(family="Segoe UI", size=22, weight="bold"),
            text_color=("#15803D", "#34D399"),
        )
        self.lbl_result_pred.pack(anchor="w", padx=14, pady=(2, 10))

        # Barras de Probabilidad
        self.card_probs = ctk.CTkFrame(col_right, fg_color=("#F8FAFC", "#0F172A"), corner_radius=10)
        self.card_probs.grid(row=1, column=0, sticky="ew", padx=14, pady=6)

        ctk.CTkLabel(
            self.card_probs,
            text="Confianza / Probabilidad por Clase:",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
        ).pack(anchor="w", padx=12, pady=(8, 4))

        self.prob_bars_container = ctk.CTkFrame(self.card_probs, fg_color="transparent")
        self.prob_bars_container.pack(fill="x", padx=12, pady=(0, 8))

        # Vista Previa Gráfica 2D
        self.infer_plot_frame = ctk.CTkFrame(col_right, corner_radius=8, fg_color=("#FFFFFF", "#1E293B"))
        self.infer_plot_frame.grid(row=2, column=0, sticky="nsew", padx=14, pady=(6, 8))

        # Botón rápido para ir al agente
        btn_quick_explain = ctk.CTkButton(
            col_right,
            text="Explicar Diagnóstico con Agente Groq AI",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            height=36,
            fg_color=("#7C3AED", "#7C3AED"),
            hover_color=("#6D28D9", "#6D28D9"),
            command=self._explain_with_agent_action,
        )
        btn_quick_explain.grid(row=3, column=0, sticky="ew", padx=14, pady=(4, 12))

        return view

    # ====================================================
    # 3. VISTA: AGENTE EXPERTO IA (GROQ / LLM)
    # ====================================================
    def _create_agent_view(self):
        view = ctk.CTkFrame(self.view_container, fg_color="transparent")
        view.grid_columnconfigure(0, weight=1)
        view.grid_rowconfigure(2, weight=1)

        # Header
        hdr = ctk.CTkFrame(view, fg_color="transparent")
        hdr.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        ctk.CTkLabel(
            hdr,
            text="Sistema Experto Inteligente (Agente LLM Groq)",
            font=ctk.CTkFont(family="Segoe UI", size=20, weight="bold"),
        ).pack(anchor="w")
        ctk.CTkLabel(
            hdr,
            text="Módulo de razonamiento explicativo: Justifica las predicciones con análisis taxonómico botánico y matemática del modelo.",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color=("#64748B", "#94A3B8"),
        ).pack(anchor="w")

        # Barra de Configuración de Groq
        cfg_card = ctk.CTkFrame(view, corner_radius=12, fg_color=("#FFFFFF", "#1E293B"))
        cfg_card.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        cfg_card.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(cfg_card, text="Groq API Key:", font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold")).grid(row=0, column=0, padx=(16, 8), pady=12, sticky="w")
        self.entry_groq_key = ctk.CTkEntry(
            cfg_card,
            textvariable=self.groq_api_key_var,
            show="•",
            height=34,
            placeholder_text="gsk_...",
            font=ctk.CTkFont(family="Segoe UI", size=12),
        )
        self.entry_groq_key.grid(row=0, column=1, padx=6, pady=12, sticky="ew")

        btn_toggle_show = ctk.CTkButton(
            cfg_card,
            text="Mostrar/Ocultar",
            width=36,
            height=34,
            fg_color=("#64748B", "#334155"),
            command=self._toggle_api_key_visibility,
        )
        btn_toggle_show.grid(row=0, column=2, padx=4, pady=12)

        btn_save_key = ctk.CTkButton(
            cfg_card,
            text="Guardar Key",
            width=100,
            height=34,
            fg_color=("#0D9488", "#0D9488"),
            hover_color=("#0F766E", "#0F766E"),
            command=self._save_api_key_action,
        )
        btn_save_key.grid(row=0, column=3, padx=4, pady=12)

        ctk.CTkLabel(cfg_card, text="Modelo:", font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold")).grid(row=0, column=4, padx=(12, 6), pady=12)
        cmb_models = ctk.CTkOptionMenu(
            cfg_card,
            values=self.groq_agent.available_models,
            variable=self.groq_model_var,
            height=34,
            width=190,
            font=ctk.CTkFont(family="Segoe UI", size=11),
        )
        cmb_models.grid(row=0, column=5, padx=(0, 16), pady=12)

        # Tarjeta del Informe Generado
        report_card = ctk.CTkFrame(view, corner_radius=12, fg_color=("#FFFFFF", "#1E293B"))
        report_card.grid(row=2, column=0, sticky="nsew", pady=0)
        report_card.grid_columnconfigure(0, weight=1)
        report_card.grid_rowconfigure(1, weight=1)

        # Header de acciones del reporte
        rep_hdr = ctk.CTkFrame(report_card, fg_color="transparent")
        rep_hdr.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 6))

        btn_gen = ctk.CTkButton(
            rep_hdr,
            text="Generar Explicación con Agente Groq",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            height=36,
            fg_color=("#7C3AED", "#7C3AED"),
            hover_color=("#6D28D9", "#6D28D9"),
            command=self._explain_with_agent_action,
        )
        btn_gen.pack(side="left", padx=(0, 10))

        btn_copy = ctk.CTkButton(
            rep_hdr,
            text="Copiar",
            width=80,
            height=36,
            fg_color=("#64748B", "#334155"),
            command=self._copy_explanation_action,
        )
        btn_copy.pack(side="left", padx=4)

        btn_export = ctk.CTkButton(
            rep_hdr,
            text="Exportar Markdown",
            width=140,
            height=36,
            fg_color=("#64748B", "#334155"),
            command=self._export_explanation_action,
        )
        btn_export.pack(side="left", padx=4)

        self.lbl_groq_pill = ctk.CTkLabel(
            rep_hdr,
            text="API: Conectado" if self.groq_agent.is_configured() else "API: No configurada",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            text_color=("#16A34A", "#4ADE80") if self.groq_agent.is_configured() else ("#D97706", "#FACC15"),
        )
        self.lbl_groq_pill.pack(side="right", padx=6)

        # Área de Texto con Scroll
        self.txt_explanation = ctk.CTkTextbox(
            report_card,
            corner_radius=8,
            font=ctk.CTkFont(family="Segoe UI", size=13),
            wrap="word",
        )
        self.txt_explanation.grid(row=1, column=0, sticky="nsew", padx=16, pady=(4, 16))
        self.txt_explanation.insert(
            "1.0",
            "Bienvenido al Módulo de Explicación del Sistema Experto.\n\n"
            "1. Configure su muestra en la pestaña 'Inferencia en Vivo' o use los presets de Iris.\n"
            "2. Presione el botón 'Generar Explicación con Agente Groq'.\n"
            "3. El LLM analizará la justificación taxonómica, importancia morfofisiológica de pétalos/sépalos y el fundamento matemático del algoritmo seleccionado."
        )

        return view

    # ====================================================
    # 4. VISTA: EXPLORADOR DEL DATASET & ESTADÍSTICAS
    # ====================================================
 

    def _create_explorer_view(self):

        view = ctk.CTkFrame(
            self.view_container,
            fg_color="transparent"
        )

        view.grid_columnconfigure(0, weight=1)
        view.grid_rowconfigure(1, weight=1)

        # ====================================================
        # ESTILOS PARA TTk
        # ====================================================

        style = ttk.Style()

        # Evita que el tema nativo de Windows interfiera
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        # Colores compatibles con CustomTkinter
        bg_light = "#FFFFFF"
        bg_dark = "#1E293B"

        fg_light = "#0F172A"
        fg_dark = "#E2E8F0"

        heading_light = "#E2E8F0"
        heading_dark = "#334155"

        selected_bg = "#2563EB"
        selected_fg = "#FFFFFF"

        # Frame de ttk
        style.configure(
            "Explorer.TFrame",
            background=bg_light
        )

        # Treeview
        style.configure(
            "Explorer.Treeview",
            background=bg_light,
            foreground=fg_light,
            fieldbackground=bg_light,
            rowheight=32,
            font=("Segoe UI", 10),
            borderwidth=0
        )

        # Encabezados
        style.configure(
            "Explorer.Treeview.Heading",
            background=heading_light,
            foreground=fg_light,
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            padding=(10, 8)
        )

        # Selección
        style.map(
            "Explorer.Treeview",
            background=[
                ("selected", selected_bg)
            ],
            foreground=[
                ("selected", selected_fg)
            ]
        )

        # ====================================================
        # HEADER
        # ====================================================

        hdr = ctk.CTkFrame(
            view,
            fg_color="transparent"
        )

        hdr.grid(
            row=0,
            column=0,
            sticky="ew",
            pady=(0, 10)
        )

        ctk.CTkLabel(
            hdr,
            text="Explorador de Datos & Matriz de Correlación",
            font=ctk.CTkFont(
                family="Segoe UI",
                size=20,
                weight="bold"
            )
        ).pack(anchor="w")

        ctk.CTkLabel(
            hdr,
            text=(
                "Inspección visual de registros, estadísticas univariadas "
                "y correlaciones de Pearson entre atributos."
            ),
            font=ctk.CTkFont(
                family="Segoe UI",
                size=12
            ),
            text_color=("#64748B", "#94A3B8")
        ).pack(anchor="w")

        # ====================================================
        # TABVIEW
        # ====================================================

        tabview = ctk.CTkTabview(
            view,
            corner_radius=12,
            fg_color=("#FFFFFF", "#1E293B")
        )

        tabview.grid(
            row=1,
            column=0,
            sticky="nsew"
        )

        self.tab_table = tabview.add("Registros del Dataset")
        self.tab_stats = tabview.add("Estadísticas Descriptivas")
        self.tab_corr = tabview.add("Mapa de Correlación")

        # ====================================================
        # A. TABLA DEL DATASET
        # ====================================================

        self.tab_table.grid_rowconfigure(0, weight=1)
        self.tab_table.grid_columnconfigure(0, weight=1)

        tree_frame = ttk.Frame(
            self.tab_table,
            style="Explorer.TFrame"
        )

        tree_frame.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=10,
            pady=10
        )

        tree_frame.grid_rowconfigure(0, weight=1)
        tree_frame.grid_columnconfigure(0, weight=1)

        self.tree_dataset = ttk.Treeview(
            tree_frame,
            show="headings",
            selectmode="browse",
            style="Explorer.Treeview"
        )

        sb_y = ttk.Scrollbar(
            tree_frame,
            orient="vertical",
            command=self.tree_dataset.yview
        )

        sb_x = ttk.Scrollbar(
            tree_frame,
            orient="horizontal",
            command=self.tree_dataset.xview
        )

        self.tree_dataset.configure(
            yscrollcommand=sb_y.set,
            xscrollcommand=sb_x.set
        )

        self.tree_dataset.grid(
            row=0,
            column=0,
            sticky="nsew"
        )

        sb_y.grid(
            row=0,
            column=1,
            sticky="ns"
        )

        sb_x.grid(
            row=1,
            column=0,
            sticky="ew"
        )

        # ====================================================
        # B. ESTADÍSTICAS DESCRIPTIVAS
        # ====================================================

        self.tab_stats.grid_rowconfigure(0, weight=1)
        self.tab_stats.grid_columnconfigure(0, weight=1)

        stats_tree_frame = ttk.Frame(
            self.tab_stats,
            style="Explorer.TFrame"
        )

        stats_tree_frame.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=10,
            pady=10
        )

        stats_tree_frame.grid_rowconfigure(0, weight=1)
        stats_tree_frame.grid_columnconfigure(0, weight=1)

        self.tree_stats = ttk.Treeview(
            stats_tree_frame,
            show="headings",
            selectmode="browse",
            style="Explorer.Treeview"
        )

        self.tree_stats.grid(
            row=0,
            column=0,
            sticky="nsew"
        )

        # ====================================================
        # C. MAPA DE CORRELACIÓN
        # ====================================================

        self.tab_corr.grid_rowconfigure(0, weight=1)
        self.tab_corr.grid_columnconfigure(0, weight=1)

        self.corr_canvas_frame = ctk.CTkFrame(
            self.tab_corr,
            fg_color="transparent"
        )

        self.corr_canvas_frame.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=10,
            pady=10
        )

        return view


    # ====================================================
    # 5. VISTA: CENTRO DE VISUALIZACIONES HD
    # ====================================================
    def _create_plots_view(self):
        view = ctk.CTkFrame(self.view_container, fg_color="transparent")
        view.grid_columnconfigure(0, weight=1)
        view.grid_rowconfigure(1, weight=1)

        # Header
        hdr = ctk.CTkFrame(view, fg_color="transparent")
        hdr.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ctk.CTkLabel(
            hdr,
            text="Centro de Visualizaciones de Alta Definición",
            font=ctk.CTkFont(family="Segoe UI", size=20, weight="bold"),
        ).pack(anchor="w")
        ctk.CTkLabel(
            hdr,
            text="Explore gráficos detallados e interactivos con herramientas de zoom, desplazamiento y exportación a imagen.",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color=("#64748B", "#94A3B8"),
        ).pack(anchor="w")

        # Tabview para Gráficos
        self.plot_tabview = ctk.CTkTabview(
            view,
            corner_radius=12,
            fg_color=("#FFFFFF", "#1E293B"),
            command=self._on_plot_tabview_changed,
        )
        self.plot_tabview.grid(row=1, column=0, sticky="nsew")

        self.ptab_cm = self.plot_tabview.add("Matriz de Confusión")
        self.ptab_tree = self.plot_tabview.add("Árbol ID3")
        self.ptab_knn = self.plot_tabview.add("Vecinos K-NN 2D")
        self.ptab_elbow = self.plot_tabview.add("Gráfica Codo")
        self.ptab_kmeans = self.plot_tabview.add("Clusters PCA 2D")

        for tab in [self.ptab_cm, self.ptab_tree, self.ptab_knn, self.ptab_elbow, self.ptab_kmeans]:
            tab.grid_rowconfigure(0, weight=1)
            tab.grid_columnconfigure(0, weight=1)

        return view

    # ----------------------------------------------------
    # STATUS BAR
    # ----------------------------------------------------
    def _build_status_bar(self):
        status_bar = ctk.CTkFrame(self, height=28, corner_radius=0, fg_color=("#E2E8F0", "#0F172A"))
        status_bar.grid(row=1, column=0, columnspan=2, sticky="ew")

        self.lbl_status = ctk.CTkLabel(
            status_bar,
            text="Listo. Sistema ML inicializado correctamente.",
            font=ctk.CTkFont(family="Segoe UI", size=11),
            text_color=("#475569", "#94A3B8"),
        )
        self.lbl_status.pack(side="left", padx=16, pady=2)

    # ----------------------------------------------------
    # ACCIONES Y LOGICA DE EVENTOS
    # ----------------------------------------------------
    def _change_appearance_mode(self, new_mode):
        ctk.set_appearance_mode(new_mode)
        # Re-renderizar gráficos con el tema correspondiente
        self.after(50, self._refresh_all_plots)

    def _refresh_all_plots(self):
        self._update_infer_scatter_plot()
        self._render_active_visualization()
        self._render_corr_heatmap()

    def _auto_load_default_dataset(self):
        try:
            info = self.ml.ensure_default_dataset("fisheriris.csv")
            self._update_dataset_ui(info)
            # Entrenar modelo ID3 inicial
            self._train_model_action()
        except Exception as e:
            self._set_status(f"Nota de inicio: {str(e)}")

    def _browse_dataset(self):
        f = filedialog.askopenfilename(
            title="Seleccionar Dataset CSV",
            filetypes=[("Archivos CSV (*.csv)", "*.csv"), ("Todos los archivos", "*.*")],
        )
        if f:
            self.dataset_path_var.set(f)
            self._load_dataset_action()

    def _load_dataset_action(self):
        path = self.dataset_path_var.get().strip()
        if not path:
            messagebox.showwarning("Atención", "Seleccione una ruta de dataset válida.")
            return
        try:
            info = self.ml.load_dataset(path)
            self._update_dataset_ui(info)
            self._set_status(f"Dataset cargado: {os.path.basename(path)} ({info['rows']} filas)")
            messagebox.showinfo("Éxito", f"Dataset cargado correctamente:\n• Filas: {info['rows']}\n• Atributos ({len(info['features'])}): {', '.join(info['features'])}\n• Clases ({len(info['classes'])}): {', '.join(info['classes'])}")
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo cargar el dataset:\n{str(e)}")

    def _update_dataset_ui(self, info):
        self.lbl_dataset_pill.configure(
            text=f"Filas: {info['rows']} | Atributos ({len(info['features'])}): {', '.join(info['features'])} | Clases: {', '.join(info['classes'])}"
        )
        self._generate_dynamic_attribute_inputs(info["features"])
        self._refresh_explorer_data()

    def _generate_dynamic_attribute_inputs(self, feature_names):
        for widget in self.attr_inputs_frame.winfo_children():
            widget.destroy()
        self.attr_controls.clear()

        # Calcular rangos típicos para sliders si es posible
        for idx, feat in enumerate(feature_names):
            row_frame = ctk.CTkFrame(self.attr_inputs_frame, fg_color=("#F8FAFC", "#0F172A"), corner_radius=8)
            row_frame.pack(fill="x", pady=4, padx=2)
            row_frame.grid_columnconfigure(1, weight=1)

            ctk.CTkLabel(
                row_frame,
                text=f"{feat}:",
                font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
                width=130,
                anchor="w",
            ).grid(row=0, column=0, padx=10, pady=8, sticky="w")

            min_val = 0.0
            max_val = 10.0
            if self.ml.df is not None and feat in self.ml.df.columns:
                try:
                    min_val = float(self.ml.df[feat].min())
                    max_val = float(self.ml.df[feat].max())
                except Exception:
                    pass

            var = tk.StringVar(value=f"{min_val:.1f}")

            # Slider y Entry sincronizados
            def _make_slider_sync(v, s):
                def _sync(val):
                    v.set(f"{val:.2f}")
                return _sync

            slider = ctk.CTkSlider(
                row_frame,
                from_=min_val,
                to=max_val,
                width=130,
            )
            slider.set(min_val)
            slider.configure(command=_make_slider_sync(var, slider))
            slider.grid(row=0, column=1, padx=6, pady=8, sticky="ew")

            def _make_entry_sync(s, v):
                def _sync(*args):
                    try:
                        val = float(v.get())
                        s.set(val)
                    except Exception:
                        pass
                return _sync

            var.trace_add("write", _make_entry_sync(slider, var))

            entry = ctk.CTkEntry(
                row_frame,
                textvariable=var,
                width=65,
                height=28,
                font=ctk.CTkFont(family="Segoe UI", size=11),
            )
            entry.grid(row=0, column=2, padx=(6, 10), pady=8)

            self.attr_controls[feat] = {
                "var": var,
                "slider": slider,
                "min": min_val,
                "max": max_val,
            }

    def _set_sample_values(self, values):
        features = list(self.attr_controls.keys())
        for i, val in enumerate(values):
            if i < len(features):
                self.attr_controls[features[i]]["var"].set(str(val))
                self.attr_controls[features[i]]["slider"].set(val)
        # Ejecutar clasificación automática
        self._classify_action()

    def _set_random_sample(self):
        if self.ml.df is None:
            return
        sample = self.ml.df.sample(n=1).iloc[0]
        for feat in self.attr_controls.keys():
            if feat in sample:
                val = float(sample[feat])
                self.attr_controls[feat]["var"].set(f"{val:.2f}")
                self.attr_controls[feat]["slider"].set(val)
        self._classify_action()

    def _calc_elbow_action(self):
        try:
            self._set_status("Calculando Método del Codo para K-Means...")
            m = self.ml.train_kmeans()
            opt_k = m.get("optimal_k_elbow", 3)
            self.kmeans_k_var.set(opt_k)
            self._render_alg_parameters_controls()
            messagebox.showinfo("Método del Codo", f"El valor óptimo de clusters calculado automáticamente es: k = {opt_k}\n(WCSS / Inercia minimizada).")
            self._set_status(f"Codo calculado: k óptimo = {opt_k}")
        except Exception as e:
            messagebox.showerror("Error en K-Means", str(e))

    def _train_model_action(self):
        alg = self.alg_choice_var.get()
        split_str = self.holdout_var.get()
        test_size_map = {"70-30": 0.30, "80-20": 0.20, "90-10": 0.10}
        test_size = test_size_map.get(split_str, 0.30)

        try:
            if alg == "kmeans":
                k = self.kmeans_k_var.get()
                metrics = self.ml.train_kmeans(n_clusters=k)
                self.lbl_kpi_acc.configure(text="No Sup.")
                sil = metrics.get("silhouette_score", 0)
                self.lbl_kpi_f1.configure(text=f"Sil: {sil:.2f}")
                self.lbl_kpi_samples.configure(text=f"Inercia: {metrics.get('inertia', 0):.1f}")
                self.lbl_kpi_extra_title.configure(text="Clusters")
                self.lbl_kpi_extra.configure(text=f"{k} clusters")
                self.current_model_name_var.set(f"K-Means (k={k}, Sil={sil:.2f})")
                self._set_status(f"Modelo K-Means entrenado con k={k}.")
            else:
                criterion = self.tree_criterion_var.get()
                k_val = self.knn_k_var.get()
                metrics = self.ml.train(
                    algorithm=alg,
                    test_size=test_size,
                    criterion=criterion,
                    n_neighbors=k_val,
                )
                acc_pct = metrics["accuracy"] * 100
                self.lbl_kpi_acc.configure(text=f"{acc_pct:.1f}%")
                self.lbl_kpi_f1.configure(text=f"{metrics['f1_score']:.2f} / {metrics['recall']:.2f}")
                self.lbl_kpi_samples.configure(text=f"{metrics['train_samples']} / {metrics['test_samples']}")
                self.lbl_kpi_extra_title.configure(text="Clases")
                self.lbl_kpi_extra.configure(text=f"{len(metrics['classes'])} clases")

                alg_name = "ID3 (Árbol)" if alg == "id3" else f"K-NN (k={k_val})"
                self.current_model_name_var.set(f"{alg_name} • {acc_pct:.1f}%")
                self._set_status(f"Modelo {alg_name} entrenado exitosamente. Precisión: {acc_pct:.1f}%")

            self._refresh_all_plots()

        except Exception as e:
            messagebox.showerror("Error de Entrenamiento", str(e))

    def _save_model_action(self):
        if self.ml.current_model is None:
            messagebox.showwarning("Atención", "No hay ningún modelo entrenado para guardar.")
            return
        def_file = f"modelo_{self.ml.current_model_type}_iris.joblib"
        path = filedialog.asksaveasfilename(
            title="Guardar Modelo Entrenado",
            initialfile=def_file,
            filetypes=[("Modelos Joblib (*.joblib)", "*.joblib"), ("Todos los archivos", "*.*")],
        )
        if path:
            try:
                self.ml.save_model(path)
                self._set_status(f"Modelo guardado en: {os.path.basename(path)}")
                messagebox.showinfo("Guardado", f"Modelo serializado con éxito en:\n{path}")
            except Exception as e:
                messagebox.showerror("Error al Guardar", str(e))

    def _load_joblib_action(self):
        path = filedialog.askopenfilename(
            title="Cargar Modelo Joblib",
            filetypes=[("Modelos Joblib (*.joblib)", "*.joblib"), ("Todos los archivos", "*.*")],
        )
        if path:
            try:
                info = self.ml.load_model(path)
                self._generate_dynamic_attribute_inputs(info["features"])
                m_type = info["model_type"].upper()
                acc_txt = f" ({info['metrics'].get('accuracy', 0)*100:.1f}%)" if "accuracy" in info.get("metrics", {}) else ""
                self.current_model_name_var.set(f"Cargado: {m_type}{acc_txt}")
                self._set_status(f"Modelo cargado desde: {os.path.basename(path)}")
                messagebox.showinfo("Modelo Cargado", f"Modelo {m_type} cargado correctamente.")
                self._refresh_all_plots()
            except Exception as e:
                messagebox.showerror("Error al Cargar", str(e))

    def _classify_action(self):
        if self.ml.current_model is None:
            messagebox.showwarning("Atención", "Entrene o cargue un modelo primero.")
            return

        feat_dict = {}
        try:
            for feat, ctrl in self.attr_controls.items():
                val_str = ctrl["var"].get().strip()
                if not val_str:
                    raise ValueError(f"El campo '{feat}' no puede estar vacío.")
                feat_dict[feat] = float(val_str)
        except ValueError as ve:
            messagebox.showerror("Valor Inválido", str(ve))
            return

        try:
            res = self.ml.predict(feat_dict)
            pred = res["prediction"]

            # Actualizar badge
            self.lbl_result_pred.configure(text=f"{pred.upper()}")

            # Actualizar barras de probabilidad
            for w in self.prob_bars_container.winfo_children():
                w.destroy()

            if res.get("probabilities"):
                for cls_name, prob in res["probabilities"].items():
                    row = ctk.CTkFrame(self.prob_bars_container, fg_color="transparent")
                    row.pack(fill="x", pady=2)

                    ctk.CTkLabel(row, text=f"{cls_name}:", width=110, anchor="w", font=ctk.CTkFont(size=11)).pack(side="left")
                    pbar = ctk.CTkProgressBar(row, height=12, corner_radius=6)
                    pbar.set(prob)
                    # Colores dinámicos
                    if prob > 0.6:
                        pbar.configure(progress_color="#10B981")
                    elif prob > 0.3:
                        pbar.configure(progress_color="#3B82F6")
                    else:
                        pbar.configure(progress_color="#64748B")
                    pbar.pack(side="left", fill="x", expand=True, padx=6)
                    ctk.CTkLabel(row, text=f"{prob*100:.1f}%", width=45, anchor="e", font=ctk.CTkFont(size=11, weight="bold")).pack(side="right")
            else:
                lbl = ctk.CTkLabel(
                    self.prob_bars_container,
                    text="Asignación directa por regla de decisión / distancia a centroides.",
                    font=ctk.CTkFont(size=11),
                    text_color=("#64748B", "#94A3B8"),
                )
                lbl.pack(anchor="w", pady=4)

            self._set_status(f"Muestra clasificada como: {pred}")

            # Actualizar scatter de inferencia
            self._update_infer_scatter_plot(sample_point=feat_dict)

        except Exception as e:
            messagebox.showerror("Error en Clasificación", str(e))

    def _update_infer_scatter_plot(self, sample_point=None):
        for w in self.infer_plot_frame.winfo_children():
            w.destroy()

        if sample_point is None and self.attr_controls:
            sample_point = {}
            for k, v in self.attr_controls.items():
                try:
                    sample_point[k] = float(v["var"].get())
                except Exception:
                    pass

        dark = self.dark_mode_var.get() == "Dark"
        fig = self.ml.render_knn_scatter_fig(sample_point=sample_point, dark_mode=dark, figsize=(4.8, 3.2))
        if fig is not None:
            canvas = FigureCanvasTkAgg(fig, master=self.infer_plot_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)
            plt.close(fig)

    # ----------------------------------------------------
    # GESTION DEL AGENTE GROQ
    # ----------------------------------------------------
    def _toggle_api_key_visibility(self):
        current_show = self.entry_groq_key.cget("show")
        self.entry_groq_key.configure(show="" if current_show == "•" else "•")

    def _save_api_key_action(self):
        key = self.groq_api_key_var.get().strip()
        self.groq_agent.set_api_key(key)
        if key:
            self.lbl_groq_pill.configure(text="API: Conectado", text_color=("#16A34A", "#4ADE80"))
            messagebox.showinfo("Groq API", "Clave de API guardada correctamente.")
        else:
            self.lbl_groq_pill.configure(text="API: No configurada", text_color=("#D97706", "#FACC15"))

    def _explain_with_agent_action(self):
        if self.ml.current_model is None:
            messagebox.showwarning("Atención", "Entrene o cargue un modelo y diagnostique una muestra primero.")
            return

        # Ir a la vista del agente
        self._show_agent_view()

        current_res = self.lbl_result_pred.cget("text")
        if "[" in current_res:
            self._classify_action()
            current_res = self.lbl_result_pred.cget("text")
            if "[" in current_res:
                return

        pred = current_res.replace("", "").strip()

        feat_dict = {}
        for feat, ctrl in self.attr_controls.items():
            feat_dict[feat] = ctrl["var"].get().strip()

        model_type = self.ml.current_model_type
        metrics = self.ml.metrics
        selected_model = self.groq_model_var.get()
        self.groq_agent.default_model = selected_model

        self.txt_explanation.delete("1.0", tk.END)
        self.txt_explanation.insert("1.0", f"Consultando al Agente Experto Groq ({selected_model})...\nAnalizando variables taxonómicas y fundamento algorítmico...")
        self._set_status("Consultando Agente Groq AI...")

        def _worker():
            explanation = self.groq_agent.explain_classification(
                prediction=pred,
                feature_values=feat_dict,
                model_type=model_type,
                model_metrics=metrics,
                dataset_name="Iris (Fisher Dataset)",
            )
            self.after(0, lambda: self._display_explanation(explanation))

        threading.Thread(target=_worker, daemon=True).start()

    def _display_explanation(self, text):
        self.txt_explanation.delete("1.0", tk.END)
        self.txt_explanation.insert("1.0", text)
        self._set_status("Explicación del Agente Experto generada exitosamente.")

    def _copy_explanation_action(self):
        text = self.txt_explanation.get("1.0", tk.END).strip()
        self.clipboard_clear()
        self.clipboard_append(text)
        self._set_status("Informe copiado al portapapeles.")
        messagebox.showinfo("Copiado", "El contenido del informe ha sido copiado al portapapeles.")

    def _export_explanation_action(self):
        text = self.txt_explanation.get("1.0", tk.END).strip()
        path = filedialog.asksaveasfilename(
            title="Exportar Informe Markdown",
            initialfile="informe_sistema_experto.md",
            filetypes=[("Archivos Markdown (*.md)", "*.md"), ("Archivos de Texto (*.txt)", "*.txt")],
        )
        if path:
            try:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(text)
                self._set_status(f"Informe exportado en: {os.path.basename(path)}")
                messagebox.showinfo("Exportado", f"Informe guardado correctamente en:\n{path}")
            except Exception as e:
                messagebox.showerror("Error al Exportar", str(e))

    # ----------------------------------------------------
    # GESTION DEL EXPLORADOR DE DATOS
    # ----------------------------------------------------
    def _refresh_explorer_data(self):
        # A. Cargar Tabla
        cols, rows = self.ml.get_preview_data(max_rows=100)
        self.tree_dataset["columns"] = cols
        for col in cols:
            self.tree_dataset.heading(col, text=col)
            self.tree_dataset.column(col, width=120, anchor="center")

        for item in self.tree_dataset.get_children():
            self.tree_dataset.delete(item)

        for row in rows:
            self.tree_dataset.insert("", "end", values=[str(v) for v in row])

        # B. Cargar Estadísticas
        stats = self.ml.get_summary_statistics()
        if stats:
            stat_cols = list(stats[0].keys())
            self.tree_stats["columns"] = stat_cols
            for col in stat_cols:
                self.tree_stats.heading(col, text=col)
                self.tree_stats.column(col, width=110, anchor="center")

            for item in self.tree_stats.get_children():
                self.tree_stats.delete(item)

            for s in stats:
                self.tree_stats.insert("", "end", values=[s[c] for c in stat_cols])

        # C. Mapa de Correlación
        self._render_corr_heatmap()

    def _render_corr_heatmap(self):
        for w in self.corr_canvas_frame.winfo_children():
            w.destroy()
        dark = self.dark_mode_var.get() == "Dark"
        fig = self.ml.render_correlation_heatmap_fig(dark_mode=dark, figsize=(6.2, 4.4))
        if fig is not None:
            canvas = FigureCanvasTkAgg(fig, master=self.corr_canvas_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)
            plt.close(fig)

    # ----------------------------------------------------
    # GESTION DE GRAFICOS HD
    # ----------------------------------------------------
    def _on_plot_tabview_changed(self):
        self._render_active_visualization()

    def _render_active_visualization(self):
        current_tab_name = self.plot_tabview.get()
        dark = self.dark_mode_var.get() == "Dark"

        tab_map = {
            "Matriz de Confusión": (self.ptab_cm, lambda: self.ml.render_confusion_matrix_fig(dark_mode=dark, figsize=(7.2, 5.0))),
            "Árbol ID3": (self.ptab_tree, lambda: self.ml.render_decision_tree_fig(dark_mode=dark, figsize=(10.5, 6.0))),
            "Vecinos K-NN 2D": (self.ptab_knn, lambda: self.ml.render_knn_scatter_fig(dark_mode=dark, figsize=(8.0, 5.2))),
            "Método del Codo": (self.ptab_elbow, lambda: self.ml.render_elbow_fig(dark_mode=dark, figsize=(7.6, 5.0))),
            "Clusters PCA 2D": (self.ptab_kmeans, lambda: self.ml.render_kmeans_pca_fig(dark_mode=dark, figsize=(8.0, 5.2))),
        }

        if current_tab_name not in tab_map:
            return

        target_tab, render_fn = tab_map[current_tab_name]

        for w in target_tab.winfo_children():
            w.destroy()

        fig = render_fn()

        if fig is not None:
            # Contenedor para toolbar y canvas
            container = ctk.CTkFrame(target_tab, fg_color="transparent")
            container.pack(fill="both", expand=True, padx=8, pady=8)

            canvas = FigureCanvasTkAgg(fig, master=container)
            canvas.draw()

            toolbar = NavigationToolbar2Tk(canvas, container, pack_toolbar=False)
            toolbar.update()
            toolbar.pack(side="top", fill="x", pady=(0, 6))

            canvas.get_tk_widget().pack(side="bottom", fill="both", expand=True)
            plt.close(fig)
        else:
            lbl = ctk.CTkLabel(
                target_tab,
                text="Visualización no disponible para el algoritmo actual.\nEntrene el modelo correspondiente (ID3, K-NN o K-Means) para generar este gráfico.",
                font=ctk.CTkFont(family="Segoe UI", size=13),
                text_color=("#64748B", "#94A3B8"),
            )
            lbl.pack(expand=True)

    def _set_status(self, msg):
        self.lbl_status.configure(text=f"• {msg}")


if __name__ == "__main__":
    app = ModernMLApp()
    app.mainloop()
