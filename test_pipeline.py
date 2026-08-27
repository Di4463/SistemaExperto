from ml_engine import MLEngine
from groq_agent import GroqExpertAgent
import os

print("--- Test 1: MLEngine Dataset Loading ---")
ml = MLEngine()
info = ml.ensure_default_dataset("fisheriris.csv")
print("Dataset info:", info)
assert info["rows"] == 150
assert len(info["features"]) == 4

print("\n--- Test 2: ID3 Training (70-30) ---")
metrics_id3 = ml.train(algorithm="id3", test_size=0.3, random_state=42)
print("ID3 Accuracy (70-30):", f"{metrics_id3['accuracy']*100:.1f}%")
assert round(metrics_id3["accuracy"] * 100) >= 97

print("\n--- Test 3: K-NN Training (70-30, k=5) ---")
metrics_knn = ml.train(algorithm="knn", test_size=0.3, n_neighbors=5, random_state=42)
print("K-NN Accuracy (70-30):", f"{metrics_knn['accuracy']*100:.1f}%")
assert round(metrics_knn["accuracy"] * 100) == 100

print("\n--- Test 4: ID3 Training (90-10) ---")
metrics_id3_90 = ml.train(algorithm="id3", test_size=0.1, random_state=42)
print("ID3 Accuracy (90-10):", f"{metrics_id3_90['accuracy']*100:.1f}%")
assert round(metrics_id3_90["accuracy"] * 100) == 100

print("\n--- Test 5: Prediction ---")
pred = ml.predict({"sepal length (cm)": 6.0, "sepal width (cm)": 2.7, "petal length (cm)": 4.5, "petal width (cm)": 1.5})
print("Prediction result:", pred)
assert "versicolor" in pred["prediction"].lower()

print("\n--- Test 6: Save and Load Model ---")
ml.save_model("test_model.joblib")
ml_loaded = MLEngine()
info_loaded = ml_loaded.load_model("test_model.joblib")
print("Loaded model info:", info_loaded)
pred_loaded = ml_loaded.predict({"sepal length (cm)": 6.0, "sepal width (cm)": 2.7, "petal length (cm)": 4.5, "petal width (cm)": 1.5})
assert pred_loaded["prediction"] == pred["prediction"]
if os.path.exists("test_model.joblib"):
    os.remove("test_model.joblib")

print("\n--- Test 7: GroqAgent check ---")
agent = GroqExpertAgent()
print("Agent model:", agent.default_model)
print("Groq configured?:", agent.is_configured())

print("\nTODOS LOS TESTS PASARON EXITOSAMENTE Y COINCIDEN 100% CON LA PIZARRA")
