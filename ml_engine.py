import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
    silhouette_score,
)


class MLEngine:
    def __init__(self):
        self.df = None
        self.dataset_path = None
        self.feature_columns = []
        self.target_column = None
        self.classes = []

        # Modelo actual
        self.current_model = None
        self.current_model_type = None  # 'id3', 'knn', 'kmeans'
        self.current_model_params = {}
        self.metrics = {}

        # Partición de datos
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.y_pred = None

        # Datos para K-Means
        self.kmeans_wcss = []
        self.kmeans_k_range = list(range(1, 11))
        self.kmeans_optimal_k = 3
        self.kmeans_scaler = None
        self.kmeans_pca = None
        self.kmeans_pca_data = None
        self.kmeans_labels = None

    def ensure_default_dataset(self, path="fisheriris.csv"):
        """Genera el dataset Iris CSV si no existe y lo carga."""
        if not os.path.exists(path):
            iris = load_iris()
            df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
            df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)
            df.to_csv(path, index=False)
        return self.load_dataset(path)

    def load_dataset(self, file_path, target_col=None):
        """Carga un dataset desde archivo CSV."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Archivo no encontrado: {file_path}")

        self.df = pd.read_csv(file_path)
        self.dataset_path = file_path

        # Determinar columna objetivo (la última por defecto o la especificada)
        if target_col is None or target_col not in self.df.columns:
            self.target_column = self.df.columns[-1]
        else:
            self.target_column = target_col

        self.feature_columns = [col for col in self.df.columns if col != self.target_column]
        self.classes = sorted(list(self.df[self.target_column].dropna().unique()))

        return {
            "rows": len(self.df),
            "columns": list(self.df.columns),
            "features": self.feature_columns,
            "target": self.target_column,
            "classes": [str(c) for c in self.classes],
        }

    def get_summary_statistics(self):
        """Devuelve una lista con estadísticas descriptivas de los atributos numéricos."""
        if self.df is None:
            return []
        numeric_df = self.df[self.feature_columns].select_dtypes(include=[np.number])
        desc = numeric_df.describe().T
        stats = []
        for col in desc.index:
            stats.append({
                "Atributo": col,
                "Media": f"{desc.loc[col, 'mean']:.2f}",
                "Desv. Est.": f"{desc.loc[col, 'std']:.2f}",
                "Mín": f"{desc.loc[col, 'min']:.2f}",
                "25%": f"{desc.loc[col, '25%']:.2f}",
                "Mediana": f"{desc.loc[col, '50%']:.2f}",
                "75%": f"{desc.loc[col, '75%']:.2f}",
                "Máx": f"{desc.loc[col, 'max']:.2f}",
            })
        return stats

    def get_preview_data(self, max_rows=15):
        """Retorna las primeras filas del DataFrame cargado."""
        if self.df is None:
            return [], []
        head = self.df.head(max_rows)
        columns = list(head.columns)
        rows = head.values.tolist()
        return columns, rows

    def train(self, algorithm="id3", test_size=0.3, random_state=42, **kwargs):
        """
        Entrena el modelo supervisado seleccionado (ID3 o K-NN).
        """
        if self.df is None:
            raise ValueError("Primero debe cargar un dataset.")

        X = self.df[self.feature_columns]
        y = self.df[self.target_column]

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        algorithm = algorithm.lower()
        if algorithm in ["id3", "decision_tree", "arbol"]:
            criterion = kwargs.get("criterion", "entropy")
            max_depth = kwargs.get("max_depth", None)
            model = DecisionTreeClassifier(
                criterion=criterion,
                max_depth=max_depth,
                random_state=random_state
            )
            model_type = "id3"
            params = {"criterion": criterion, "max_depth": max_depth, "random_state": random_state}
        elif algorithm in ["knn", "k-nn", "k_neighbors"]:
            k = kwargs.get("n_neighbors", 5)
            weights = kwargs.get("weights", "uniform")
            metric = kwargs.get("metric", "minkowski")
            model = KNeighborsClassifier(n_neighbors=k, weights=weights, metric=metric)
            model_type = "knn"
            params = {"n_neighbors": k, "weights": weights, "metric": metric}
        else:
            raise ValueError(f"Algoritmo supervisado no soportado: {algorithm}")

        model.fit(self.X_train, self.y_train)
        self.current_model = model
        self.current_model_type = model_type
        self.current_model_params = params

        # Evaluación
        self.y_pred = model.predict(self.X_test)
        acc = accuracy_score(self.y_test, self.y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            self.y_test, self.y_pred, average="weighted", zero_division=0
        )
        cm = confusion_matrix(self.y_test, self.y_pred)
        report = classification_report(self.y_test, self.y_pred, zero_division=0)

        self.metrics = {
            "algorithm": model_type,
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1_score": float(f1),
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
            "test_size": test_size,
            "train_samples": len(self.X_train),
            "test_samples": len(self.X_test),
            "classes": [str(c) for c in model.classes_],
        }

        return self.metrics

    def train_kmeans(self, n_clusters=None, random_state=42):
        """
        Calcula el método del codo (WCSS) y ajusta un modelo KMeans no supervisado.
        Si n_clusters es None, calcula automáticamente el codo óptimo.
        """
        if self.df is None:
            raise ValueError("Primero debe cargar un dataset.")

        X = self.df[self.feature_columns].select_dtypes(include=[np.number]).values
        self.kmeans_scaler = StandardScaler()
        X_scaled = self.kmeans_scaler.fit_transform(X)

        # 1. Calcular WCSS para k de 1 a 10
        self.kmeans_wcss = []
        for k in self.kmeans_k_range:
            km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
            km.fit(X_scaled)
            self.kmeans_wcss.append(km.inertia_)

        # 2. Calcular codo automático por distancia ortogonal (compatible con NumPy 2.x)
        p1 = np.array([float(self.kmeans_k_range[0]), float(self.kmeans_wcss[0])])
        p2 = np.array([float(self.kmeans_k_range[-1]), float(self.kmeans_wcss[-1])])
        v = p2 - p1
        norm_v = np.linalg.norm(v)
        distances = []
        for i, k_val in enumerate(self.kmeans_k_range):
            p = np.array([float(k_val), float(self.kmeans_wcss[i])])
            u = p1 - p
            cross_2d = v[0] * u[1] - v[1] * u[0]
            d = np.abs(cross_2d) / norm_v if norm_v > 0 else 0.0
            distances.append(d)

        self.kmeans_optimal_k = self.kmeans_k_range[int(np.argmax(distances))]
        chosen_k = n_clusters if n_clusters is not None else self.kmeans_optimal_k

        # 3. Entrenar K-Means con k elegido
        model = KMeans(n_clusters=chosen_k, random_state=random_state, n_init=10)
        self.kmeans_labels = model.fit_predict(X_scaled)

        # 4. Proyección PCA a 2D para visualización
        self.kmeans_pca = PCA(n_components=2)
        self.kmeans_pca_data = self.kmeans_pca.fit_transform(X_scaled)

        sil_score = -1.0
        if chosen_k > 1:
            try:
                sil_score = float(silhouette_score(X_scaled, self.kmeans_labels))
            except Exception:
                sil_score = 0.0

        self.current_model = model
        self.current_model_type = "kmeans"
        self.current_model_params = {"n_clusters": chosen_k, "inertia": float(model.inertia_)}

        self.metrics = {
            "algorithm": "kmeans",
            "k_clusters": chosen_k,
            "optimal_k_elbow": self.kmeans_optimal_k,
            "inertia": float(model.inertia_),
            "silhouette_score": sil_score,
            "cluster_counts": {f"Cluster {c}": int(np.sum(self.kmeans_labels == c)) for c in range(chosen_k)},
            "classes": [f"Cluster {c}" for c in range(chosen_k)],
        }

        return self.metrics

    def predict(self, feature_values_dict):
        """
        Predice la clase o cluster para un diccionario de valores {nombre_columna: valor}.
        """
        if self.current_model is None:
            raise ValueError("No hay ningún modelo entrenado o cargado.")

        input_data = []
        for col in self.feature_columns:
            if col not in feature_values_dict:
                raise ValueError(f"Falta el valor para el atributo: {col}")
            try:
                input_data.append(float(feature_values_dict[col]))
            except ValueError:
                raise ValueError(f"El valor para '{col}' debe ser numérico: {feature_values_dict[col]}")

        input_df = pd.DataFrame([input_data], columns=self.feature_columns)

        if self.current_model_type == "kmeans":
            X_scaled = self.kmeans_scaler.transform(input_df.values)
            pred = self.current_model.predict(X_scaled)[0]
            return {
                "prediction": f"Cluster {pred}",
                "probabilities": None,
                "features_used": dict(zip(self.feature_columns, input_data)),
                "raw_pred": int(pred),
            }

        prediction = self.current_model.predict(input_df)[0]
        probabilities = None
        if hasattr(self.current_model, "predict_proba"):
            probs = self.current_model.predict_proba(input_df)[0]
            probabilities = {str(c): float(p) for c, p in zip(self.current_model.classes_, probs)}

        return {
            "prediction": str(prediction),
            "probabilities": probabilities,
            "features_used": dict(zip(self.feature_columns, input_data)),
        }

    def save_model(self, filepath):
        """Guarda el modelo actual con metadatos en un archivo .joblib."""
        if self.current_model is None:
            raise ValueError("No hay modelo para guardar.")

        payload = {
            "model": self.current_model,
            "model_type": self.current_model_type,
            "model_params": self.current_model_params,
            "feature_columns": self.feature_columns,
            "target_column": self.target_column,
            "classes": [str(c) for c in getattr(self.current_model, "classes_", self.classes)],
            "metrics": self.metrics,
            "kmeans_scaler": self.kmeans_scaler,
            "kmeans_pca": self.kmeans_pca,
        }

        joblib.dump(payload, filepath)
        return True

    def load_model(self, filepath):
        """Carga un modelo .joblib y restablece las características y clases."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"No existe el archivo: {filepath}")

        loaded = joblib.load(filepath)

        if isinstance(loaded, dict) and "model" in loaded:
            self.current_model = loaded["model"]
            self.current_model_type = loaded.get("model_type", "unknown")
            self.current_model_params = loaded.get("model_params", {})
            self.feature_columns = loaded.get("feature_columns", [])
            self.target_column = loaded.get("target_column", "Target")
            self.classes = loaded.get("classes", [])
            self.metrics = loaded.get("metrics", {})
            self.kmeans_scaler = loaded.get("kmeans_scaler", None)
            self.kmeans_pca = loaded.get("kmeans_pca", None)
        else:
            self.current_model = loaded
            if isinstance(loaded, DecisionTreeClassifier):
                self.current_model_type = "id3"
            elif isinstance(loaded, KNeighborsClassifier):
                self.current_model_type = "knn"
            elif isinstance(loaded, KMeans):
                self.current_model_type = "kmeans"
            else:
                self.current_model_type = "sklearn_model"
            if hasattr(loaded, "feature_names_in_"):
                self.feature_columns = list(loaded.feature_names_in_)
            elif self.df is not None:
                self.feature_columns = [col for col in self.df.columns if col != self.target_column]
            self.classes = list(getattr(loaded, "classes_", []))
            self.metrics = {}

        return {
            "model_type": self.current_model_type,
            "features": self.feature_columns,
            "classes": [str(c) for c in self.classes],
            "metrics": self.metrics,
        }

    # ----------------------------------------------------
    # RENDERIZADO DE GRÁFICOS ADAPTABLES (DARK / LIGHT THEME)
    # ----------------------------------------------------
    def _apply_theme_style(self, fig, ax, dark_mode=True):
        """Aplica colores modernos y legibles según el tema oscuro o claro."""
        bg_color = "#1E293B" if dark_mode else "#FFFFFF"
        text_color = "#F1F5F9" if dark_mode else "#0F172A"
        grid_color = "#334155" if dark_mode else "#E2E8F0"
        spine_color = "#475569" if dark_mode else "#CBD5E1"

        fig.patch.set_facecolor(bg_color)
        if isinstance(ax, (list, np.ndarray)):
            axes_list = ax.flatten()
        else:
            axes_list = [ax]

        for a in axes_list:
            a.set_facecolor(bg_color)
            a.tick_params(colors=text_color, labelsize=9)
            a.xaxis.label.set_color(text_color)
            a.yaxis.label.set_color(text_color)
            a.title.set_color(text_color)
            for spine in a.spines.values():
                spine.set_color(spine_color)
            a.grid(True, linestyle="--", alpha=0.4, color=grid_color)

    def render_confusion_matrix_fig(self, dark_mode=True, figsize=(5.6, 4.2)):
        """Genera figura de Matriz de Confusión en tema Dark/Light."""
        if not self.metrics or "confusion_matrix" not in self.metrics:
            return None

        cm = np.array(self.metrics["confusion_matrix"])
        classes = self.metrics.get("classes", [str(i) for i in range(len(cm))])

        fig, ax = plt.subplots(figsize=figsize, dpi=100)
        cmap = "mako" if dark_mode else "Blues"

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=cmap,
            xticklabels=classes,
            yticklabels=classes,
            ax=ax,
            cbar=False,
            annot_kws={"size": 12, "weight": "bold", "color": "#FFFFFF" if dark_mode else "#0F172A"},
        )

        acc = self.metrics.get("accuracy", 0) * 100
        alg_name = "ID3 (Árbol)" if self.current_model_type == "id3" else "K-NN"
        ax.set_title(f"Matriz de Confusión • {alg_name} (Acc: {acc:.1f}%)", fontsize=11, fontweight="bold", pad=12)
        ax.set_xlabel("Predicción (Predicted)", fontsize=10, labelpad=8)
        ax.set_ylabel("Valor Real (Actual)", fontsize=10, labelpad=8)

        self._apply_theme_style(fig, ax, dark_mode=dark_mode)
        fig.tight_layout()
        return fig

    def render_decision_tree_fig(self, dark_mode=True, figsize=(9.5, 5.5)):
        """Genera figura del Árbol de Decisión ID3 con alta legibilidad."""
        if self.current_model is None or self.current_model_type != "id3":
            return None

        fig, ax = plt.subplots(figsize=figsize, dpi=100)
        bg_color = "#1E293B" if dark_mode else "#FFFFFF"
        text_color = "#F1F5F9" if dark_mode else "#0F172A"
        fig.patch.set_facecolor(bg_color)
        ax.set_facecolor(bg_color)

        plot_tree(
            self.current_model,
            feature_names=self.feature_columns,
            class_names=[str(c) for c in self.current_model.classes_],
            filled=True,
            rounded=True,
            fontsize=9,
            ax=ax,
        )

        ax.set_title("Estructura Jerárquica del Árbol de Decisión (Criterio: Entropía - ID3)", fontsize=11, fontweight="bold", color=text_color, pad=10)
        fig.tight_layout()
        return fig

    def render_knn_scatter_fig(self, sample_point=None, dark_mode=True, figsize=(6.8, 4.5)):
        """Genera espacio 2D K-NN con vecinos más cercanos y líneas conectoras."""
        if self.df is None or len(self.feature_columns) < 2:
            return None

        feat_x = self.feature_columns[2] if len(self.feature_columns) > 2 else self.feature_columns[0]
        feat_y = self.feature_columns[3] if len(self.feature_columns) > 3 else self.feature_columns[1]

        fig, ax = plt.subplots(figsize=figsize, dpi=100)
        palette = "bright" if dark_mode else "tab10"

        sns.scatterplot(
            data=self.df,
            x=feat_x,
            y=feat_y,
            hue=self.target_column,
            palette=palette,
            s=65,
            ax=ax,
            alpha=0.9,
            edgecolor="#FFFFFF" if dark_mode else "#1E293B",
            linewidth=0.5,
        )

        # Si se pasa un punto de muestra evaluado
        if sample_point and feat_x in sample_point and feat_y in sample_point:
            try:
                sx = float(sample_point[feat_x])
                sy = float(sample_point[feat_y])

                # Reentrenar mini modelo 2D para graficar vecinos exactos
                X_2d = self.df[[feat_x, feat_y]].values
                y_2d = self.df[self.target_column].values
                k_val = self.current_model_params.get("n_neighbors", 5) if self.current_model_type == "knn" else 5
                mini_knn = KNeighborsClassifier(n_neighbors=k_val)
                mini_knn.fit(X_2d, y_2d)

                nuevo_pt = np.array([[sx, sy]])
                distances, indices = mini_knn.kneighbors(nuevo_pt)

                # Líneas a los vecinos
                line_color = "#FACC15" if dark_mode else "#D97706"
                for idx in indices[0]:
                    vecino = X_2d[idx]
                    ax.plot([sx, vecino[0]], [sy, vecino[1]], color=line_color, linestyle="--", linewidth=1.2, zorder=4)

                ax.scatter(
                    sx,
                    sy,
                    color="#EF4444",
                    s=180,
                    edgecolor="#FFFFFF",
                    marker="X",
                    label="Muestra Evaluada",
                    zorder=6,
                )
            except Exception:
                pass

        ax.set_title(f"Espacio de Decisión K-NN ({feat_x} vs {feat_y})", fontsize=11, fontweight="bold", pad=10)
        self._apply_theme_style(fig, ax, dark_mode=dark_mode)

        # Leyenda
        leg = ax.legend(fontsize=8, loc="best", facecolor="#0F172A" if dark_mode else "#FFFFFF", edgecolor="#475569" if dark_mode else "#CBD5E1")
        if leg:
            for text in leg.get_texts():
                text.set_color("#F1F5F9" if dark_mode else "#0F172A")

        fig.tight_layout()
        return fig

    def render_elbow_fig(self, dark_mode=True, figsize=(6.2, 4.2)):
        """Genera el gráfico del Método del Codo para K-Means."""
        if not self.kmeans_wcss:
            self.train_kmeans()

        fig, ax = plt.subplots(figsize=figsize, dpi=100)
        line_color = "#38BDF8" if dark_mode else "#0284C7"
        marker_color = "#F43F5E" if dark_mode else "#E11D48"

        ax.plot(self.kmeans_k_range, self.kmeans_wcss, "o-", color=line_color, linewidth=2.5, markersize=8)
        ax.axvline(x=self.kmeans_optimal_k, color=marker_color, linestyle="--", linewidth=1.8, label=f"Codo Óptimo: k = {self.kmeans_optimal_k}")

        ax.set_title("Método del Codo (Elbow Method - K-Means)", fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Número de Clusters (k)", fontsize=10)
        ax.set_ylabel("Inercia / WCSS (Suma de distancias al cuadrado)", fontsize=10)
        self._apply_theme_style(fig, ax, dark_mode=dark_mode)

        leg = ax.legend(fontsize=9, loc="upper right", facecolor="#0F172A" if dark_mode else "#FFFFFF")
        if leg:
            for text in leg.get_texts():
                text.set_color("#F1F5F9" if dark_mode else "#0F172A")

        fig.tight_layout()
        return fig

    def render_kmeans_pca_fig(self, dark_mode=True, figsize=(6.5, 4.5)):
        """Visualización 2D de clusters K-Means mediante PCA."""
        if self.kmeans_pca_data is None or self.kmeans_labels is None:
            self.train_kmeans()

        fig, ax = plt.subplots(figsize=figsize, dpi=100)
        cmap = "viridis" if dark_mode else "tab10"

        scatter = ax.scatter(
            self.kmeans_pca_data[:, 0],
            self.kmeans_pca_data[:, 1],
            c=self.kmeans_labels,
            cmap=cmap,
            s=65,
            alpha=0.85,
            edgecolor="#FFFFFF" if dark_mode else "#1E293B",
            linewidth=0.5,
        )

        k_val = len(np.unique(self.kmeans_labels))
        ax.set_title(f"Clusters K-Means en Espacio PCA 2D (k = {k_val})", fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Componente Principal 1 (PCA 1)", fontsize=10)
        ax.set_ylabel("Componente Principal 2 (PCA 2)", fontsize=10)
        self._apply_theme_style(fig, ax, dark_mode=dark_mode)

        fig.tight_layout()
        return fig

    def render_correlation_heatmap_fig(self, dark_mode=True, figsize=(6.2, 4.6)):
        """Genera el mapa de calor de correlación de Pearson."""
        if self.df is None:
            return None

        numeric_df = self.df[self.feature_columns].select_dtypes(include=[np.number])
        corr = numeric_df.corr()

        fig, ax = plt.subplots(figsize=figsize, dpi=100)
        cmap = "rocket" if dark_mode else "coolwarm"

        sns.heatmap(
            corr,
            annot=True,
            fmt=".2f",
            cmap=cmap,
            vmin=-1,
            vmax=1,
            ax=ax,
            annot_kws={"size": 10, "weight": "bold", "color": "#FFFFFF" if dark_mode else "#0F172A"},
            cbar_kws={"shrink": 0.8},
        )

        ax.set_title("Matriz de Correlación de Atributos", fontsize=11, fontweight="bold", pad=10)
        self._apply_theme_style(fig, ax, dark_mode=dark_mode)
        fig.tight_layout()
        return fig
