# Etapa 3 - Stacking

import os
import warnings
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import cross_val_predict
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate, StratifiedKFold

# Hacemos que no nos imprima los warnings
warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
CLASES = ["Joven", "Medio", "Viejo"]

# INCISO A
# Tomo como estimadores base los 10 modelos entrenados en la Etapa 2 (se cargan desde los .pkl
# para garantizar que sean exactamente los mismos; StackingClassifier los clona y re-entrena en cada fold)
estimadores_base = []
for prefijo in ["DecisionTree", "LogReg"]:
    for i in range(1, 6):
        estimadores_base.append((f"{prefijo}_{i}", joblib.load(f"Abalone/models/{prefijo}_Conf_{i}.pkl")))

df = pd.read_csv("Abalone/processed/abalone_minable.csv")
# Axis = 1 es para marcar que es una columna
X = df.drop("Rings", axis=1)
T = df["Rings"]

# Hiperparámetros del meta-modelo, las usamos para que nuestro meta-estimador pruebe distintas intensidades de regularización
configuraciones = [
    {'C': 0.01, 'max_iter': 2000},
    {'C': 0.1,  'max_iter': 2000},
    {'C': 1.0,  'max_iter': 2000},
    {'C': 10.0, 'max_iter': 2000},
    {'C': 100.0,'max_iter': 2000}
]

# Configuramos CV-externa, que es la que separa para el stacking el train y el test manteniendo proporción de clases
cv_externo = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Realizamos las 5 ejecuciones del Stacking
resultados = []
for i, config in enumerate(configuraciones):
    print(f"\n--- Stacking: Configuración {i+1} ---")

    # Acá cv=5 hace la CV-interna (out-of-fold prediction)
    stack = StackingClassifier(estimators=estimadores_base, final_estimator=LogisticRegression(**config), cv=5, stack_method="predict_proba")
    scores = cross_validate(stack, X, T, cv=cv_externo, scoring=["accuracy", "precision_macro", "recall_macro", "f1_macro"])
    accuracy_promedio = scores['test_accuracy'].mean()
    precision_promedio = scores['test_precision_macro'].mean()
    recall_promedio = scores['test_recall_macro'].mean()
    f1_promedio = scores['test_f1_macro'].mean()

    # Guardo el resultado para esta configuración y los muestro
    resultados.append({"Configuracion": i + 1, "C": config["C"], "Accuracy": accuracy_promedio, "Precision_Macro": precision_promedio, "Recall_Macro": recall_promedio, "F1_Macro": f1_promedio})
    print(f"Accuracy promedio: {accuracy_promedio:.4f}")
    print(f"Precision Macro promedio: {precision_promedio:.4f}")
    print(f"Recall Macro promedio: {recall_promedio:.4f}")
    print(f"F1 Macro promedio: {f1_promedio:.4f}")

# Creamos un Dataframe con los resultados para ordenarlos y guardarlos en un CSV
df_resultados = pd.DataFrame(resultados)
df_resultados = df_resultados.sort_values(by="F1_Macro", ascending=False)
os.makedirs("Abalone/processed", exist_ok=True)
df_resultados.to_csv("Abalone/processed/resultados_stacking.csv", index=False)

# Mostramos los resultados finales
print("\n--- RESULTADOS FINALES DEL STACKING ---")
print(df_resultados.to_string(index=False))


# INCISO B
# Calculamos el promedio para cada métrica de todas las ejecuciones independientes
promedios_totales = df_resultados[["Accuracy", "Precision_Macro", "Recall_Macro", "F1_Macro"]].mean()
print("\n--- PROMEDIO GENERAL DE LAS CINCO EJECUCIONES ---")
print(promedios_totales)

desvios_totales = df_resultados[["Accuracy", "Precision_Macro", "Recall_Macro", "F1_Macro"]].std()
print("\n--- DESVIACION ESTANDAR ENTRE LAS CINCO EJECUCIONES ---")
print(desvios_totales)


# INCISO C
df_etapa2 = pd.read_csv("Abalone/processed/resultados_punto2.csv")
metricas = ["Accuracy", "Precision", "Recall", "F1-Score"]
promedios_etapa2 = df_etapa2.groupby("Algoritmo")[metricas].mean()

# Unificamos los nombres de las columnas para los promedios ya calculados
promedios_totales = promedios_totales.rename({"Precision_Macro": "Precision", "Recall_Macro": "Recall", "F1_Macro": "F1-Score"})

# Hacemos la comparación y agregamos Stacking con sus valores
comparacion = promedios_etapa2.copy()
comparacion.loc["Stacking"] = promedios_totales
print("\n--- COMPARACIÓN DE RESULTADOS PROMEDIO ---")
print(comparacion)

# Calculamos las diferencias entre las metricas de los modelos de la Etapa 2 y el Stacking
diferencias = promedios_etapa2.rsub(promedios_totales, axis=1)
print("\n--- DIFERENCIAS (STACKING - MODELOS INDIVIDUALES) ---")
print(diferencias)

comparacion.to_csv("Abalone/processed/comparacion_final.csv")

# Grafico comparativo Etapa 2 vs Stacking
os.makedirs("output_images", exist_ok=True)
comparacion.plot(kind="bar", figsize=(10, 6), rot=0, edgecolor="black")
plt.title("Promedio de las 5 ejecuciones: modelos individuales vs Stacking")
plt.ylabel("Valor promedio")
plt.ylim(0, 1)
plt.legend(title="Metricas")
plt.tight_layout()
plt.savefig("output_images/comparacion_stacking.png")
plt.close()

# Analisis por clase del mejor Stacking (segun F1 macro)
mejor = df_resultados.iloc[0]
config_mejor = configuraciones[int(mejor["Configuracion"]) - 1]
stack = StackingClassifier(estimators=estimadores_base, final_estimator=LogisticRegression(**config_mejor), cv=5, stack_method="predict_proba")
T_pred = cross_val_predict(stack, X, T, cv=cv_externo)
print(f"\n--- ANALISIS POR CLASE DEL MEJOR STACKING (Configuracion {int(mejor['Configuracion'])}, C={config_mejor['C']}) ---")
print(classification_report(T, T_pred, labels=CLASES, zero_division=0, digits=4))
cm = confusion_matrix(T, T_pred, labels=CLASES)
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(cm, display_labels=CLASES).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title(f"Stacking (Configuracion {int(mejor['Configuracion'])})")
ax.grid(False)
plt.tight_layout()
plt.savefig("output_images/matriz_confusion_stacking.png")
plt.close()
