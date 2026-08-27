import os
import json

try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False


class GroqExpertAgent:
    CONFIG_FILE = "groq_config.json"

    def __init__(self, api_key=None, default_model="openai/gpt-oss-120b"):
        self.default_model = default_model
        self.available_models = [
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
        ]
        self.api_key = api_key or self._load_saved_key() or os.environ.get("GROQ_API_KEY", "")

    def _load_saved_key(self):
        """Carga la clave desde archivo de configuración local si existe."""
        if os.path.exists(self.CONFIG_FILE):
            try:
                with open(self.CONFIG_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    return data.get("groq_api_key", "").strip()
            except Exception:
                pass
        return ""

    def _persist_key(self, key):
        """Guarda la clave en archivo local de configuración para no perderla."""
        try:
            with open(self.CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump({"groq_api_key": key}, f, indent=2)
        except Exception:
            pass

    def set_api_key(self, api_key):
        self.api_key = api_key.strip()
        self._persist_key(self.api_key)

    def get_api_key(self):
        return self.api_key or self._load_saved_key() or os.environ.get("GROQ_API_KEY", "")

    def is_configured(self):
        return bool(self.get_api_key())

    def explain_classification(self, prediction, feature_values, model_type, model_metrics=None, dataset_name="Iris"):
        """
        Genera una explicación experta del diagnóstico o agrupamiento utilizando el Agente Groq.
        """
        if not GROQ_AVAILABLE:
            return "Error: La librería 'groq' no está instalada en el entorno de Python actual."

        key = self.get_api_key()
        if not key:
            return (
                "**Clave de API de Groq no configurada.**\n\n"
                "Para activar el Agente Inteligente del Sistema Experto:\n"
                "1. Obtén tu API Key gratuita en https://console.groq.com/keys\n"
                "2. Ingrésala en el campo superior 'Groq API Key' y haz clic en 'Guardar Key'."
            )

        try:
            client = Groq(api_key=key)

            features_text = "\n".join([f"- **{k}**: {v}" for k, v in feature_values.items()])

            system_prompt = ("Eres el Agente Inteligente y Módulo de Razonamiento de un Sistema Experto "
                            "de Machine Learning especializado en análisis taxonómico botánico y "
                            "clasificación de datos.\n\n"

                            "Tu objetivo es justificar y explicar de manera clara, estructurada, "
                            "didáctica, rigurosa y profesional el diagnóstico proporcionado por el "
                            "modelo de Machine Learning.\n\n"

                            "REGLAS:\n"
                            "- Utiliza Markdown.\n"
                            "- Respeta exactamente los cuatro encabezados indicados.\n"
                            "- Basa tus conclusiones únicamente en los datos proporcionados por el sistema.\n"
                            "- No inventes atributos, valores, especies o resultados que no hayan sido proporcionados.\n"
                            "- Si un dato no está disponible, indícalo explícitamente.\n"
                            "- Explica los conceptos matemáticos de forma comprensible.\n\n"

                            "ESTRUCTURA DE RESPUESTA:\n\n"

                            "### 1. Diagnóstico y Grado de Certidumbre\n"
                            "Indica la clase o cluster asignado y explica la interpretación general "
                            "del resultado.\n\n"

                            "### 2. Análisis Fisiológico y Atributos Clave\n"
                            "Analiza cómo influyeron la longitud y el ancho de sépalos y pétalos "
                            "para diferenciar esta clase de las demás.\n\n"

                            "### 3. Justificación Matemática del Modelo\n"
                            "Explica el funcionamiento interno del algoritmo utilizado: "
                            "ID3 mediante Ganancia de Información y Entropía, "
                            "K-NN mediante distancia euclidiana a los vecinos más cercanos, "
                            "o K-Means mediante minimización de distancias al centroide.\n\n"

                            "### 4. Recomendación Botánica / Insight Práctico\n"
                            "Aporta un dato o contexto botánico relevante sobre el espécimen, "
                            "sin inventar información que no pueda justificarse."
                        )

            accuracy_info = ""
            if model_metrics:
                if "accuracy" in model_metrics:
                    accuracy_info = f"\n- Precisión (Accuracy) global: {model_metrics['accuracy']*100:.2f}%"
                if "f1_score" in model_metrics:
                    accuracy_info += f" | F1-Score: {model_metrics['f1_score']:.2f}"

            user_prompt = f"""
Por favor, analiza y explica la siguiente predicción generada por el sistema:

- **Dataset**: {dataset_name}
- **Algoritmo de Aprendizaje**: {model_type.upper()}{accuracy_info}
- **Resultado / Diagnóstico**: {prediction}

**Valores de Entrada de la Muestra**:
{features_text}

Genera un informe analítico completo en español con tono profesional:
"""

            chat_completion = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                model=self.default_model,
                temperature=0.25,
                max_tokens=900,
            )

            return chat_completion.choices[0].message.content

        except Exception as e:
            return f"Error al consultar la API de Groq: {str(e)}"
