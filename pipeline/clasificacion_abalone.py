import pandas as pd
import numpy as np
import os
import joblib
import warnings
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_validate, cross_val_predict, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

pd.set_option("display.width", 200)
CLASES = ["Joven", "Medio", "Viejo"]

def entrenar_y_evaluar():
    print("--- CARGA DE DATOS ---")
    ruta_csv = "Abalone/processed/abalone_minable.csv"
    
    if not os.path.exists(ruta_csv):
        print(f"Error: No se encontró {ruta_csv}. Correr el ETL primero.")
        return
        
    df = pd.read_csv(ruta_csv)
    
    X = df.drop(columns=['Rings'])
    y = df['Rings']
    
    print(f"Dataset cargado. Features: {X.shape[1]}, Registros: {X.shape[0]}")

    print("\n--- CONFIGURACION DE MODELOS E HIPERPARAMETROS ---")
    
    tree_configs = [
        {'criterion': 'gini', 'max_depth': 5, 'min_samples_split': 100, 'min_samples_leaf': 40, 'max_leaf_nodes': 6, 'random_state': 42},
        {'criterion': 'entropy', 'max_depth': 5, 'min_samples_split': 100, 'min_samples_leaf': 40, 'max_leaf_nodes': 6, 'random_state': 42},
        {'criterion': 'log_loss', 'max_depth': 8, 'min_samples_split': 80, 'min_samples_leaf': 30, 'max_leaf_nodes': 10, 'random_state': 42},
        {'criterion': 'gini', 'max_depth': 4, 'min_samples_split': 120, 'min_samples_leaf': 50, 'max_leaf_nodes': 5, 'random_state': 42},
        # Conf 5: pondera las clases por su frecuencia inversa para atacar el desbalance (Viejo = 0,9 %)
        {'criterion': 'entropy', 'max_depth': None, 'min_samples_split': 90, 'min_samples_leaf': 35, 'max_leaf_nodes': 8, 'class_weight': 'balanced', 'random_state': 42}
    ]

    logreg_configs = [
        {'C': 0.1, 'solver': 'lbfgs', 'max_iter': 1000},
        {'C': 1.0, 'solver': 'lbfgs', 'max_iter': 1000},
        {'C': 10.0, 'solver': 'lbfgs', 'max_iter': 1000},
        {'C': 1.0, 'solver': 'saga', 'penalty': 'l1', 'max_iter': 2000, "random_state": 42},
        # Conf 5: pondera las clases por su frecuencia inversa para atacar el desbalance
        {'C': 0.5, 'solver': 'newton-cg', 'max_iter': 1000, 'class_weight': 'balanced'}
    ]

    scoring = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
    cv_externo = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    resultados_totales = []
    os.makedirs("Abalone/models", exist_ok=True)

    print("\n--- ENTRENAMIENTO Y CROSS-VALIDATION ---")
    
    # Evaluación Árboles de Decisión
    print("Evaluando DecisionTree...")
    for i, config in enumerate(tree_configs):
        modelo = DecisionTreeClassifier(**config)
        nombre_ejecucion = f"DecisionTree_Conf_{i+1}"
        
        scores = cross_validate(modelo, X, y, cv=cv_externo, scoring=scoring)
        
        resultados_totales.append({
            'Algoritmo': 'DecisionTree',
            'Configuracion': f"Conf {i+1}",
            'Hiperparametros': str({k: v for k, v in config.items() if k != 'random_state'}),
            'Accuracy': np.mean(scores['test_accuracy']),
            'Precision': np.mean(scores['test_precision_macro']),
            'Recall': np.mean(scores['test_recall_macro']),
            'F1-Score': np.mean(scores['test_f1_macro'])
        })
        
        modelo.fit(X, y)
        joblib.dump(modelo, f"Abalone/models/{nombre_ejecucion}.pkl")
        print(f"[{nombre_ejecucion}] guardado.")

    # Evaluación Regresión Logística (Con StandardScaler en un Pipeline)
    print("\nEvaluando Regresion Logistica (con StandardScaler)...")
    for i, config in enumerate(logreg_configs):
        # El Pipeline asegura que la estandarización se aplique y se guarde con el modelo
        modelo = Pipeline([
            ('scaler', StandardScaler()),
            ('logreg', LogisticRegression(**config))
        ])
        nombre_ejecucion = f"LogReg_Conf_{i+1}"
        
        scores = cross_validate(modelo, X, y, cv=cv_externo, scoring=scoring)
        
        resultados_totales.append({
            'Algoritmo': 'LogisticRegression',
            'Configuracion': f"Conf {i+1}",
            'Hiperparametros': str({k: v for k, v in config.items() if k != 'random_state'}),
            'Accuracy': np.mean(scores['test_accuracy']),
            'Precision': np.mean(scores['test_precision_macro']),
            'Recall': np.mean(scores['test_recall_macro']),
            'F1-Score': np.mean(scores['test_f1_macro'])
        })
        
        modelo.fit(X, y)
        joblib.dump(modelo, f"Abalone/models/{nombre_ejecucion}.pkl")
        print(f"[{nombre_ejecucion}] guardado.")

    print("\n--- COMPARACION DE RESULTADOS ---")
    df_resultados = pd.DataFrame(resultados_totales)
    df_resultados = df_resultados.sort_values(by='F1-Score', ascending=False)

    print("\nResultados ordenados por mejor F1-Score:")
    print(df_resultados.to_string(index=False))

    ruta_resultados = "Abalone/processed/resultados_punto2.csv"
    df_resultados.to_csv(ruta_resultados, index=False)
    print(f"\nCSV generado en: {ruta_resultados}")

    # INCISO 2B - Promedio de metricas por algoritmo

    metricas = ["Accuracy", "Precision", "Recall", "F1-Score"]

    promedios = df_resultados.groupby("Algoritmo")[metricas].mean()

    print("\n--- PROMEDIO DE LAS CINCO EJECUCIONES POR ALGORITMO ---")
    print(promedios.round(4))

    promedios.to_csv(
        "Abalone/processed/promedios_clasificacion.csv"
    )

    # Desviacion estandar entre configuraciones
    desviaciones = df_resultados.groupby("Algoritmo")[metricas].std()

    print("\n--- DESVIACION ESTANDAR POR ALGORITMO ---")
    print(desviaciones.round(4))
    desviaciones.to_csv("Abalone/processed/desviaciones_clasificacion.csv")

    # Linea base: predecir siempre la clase mayoritaria
    baseline = y.value_counts(normalize=True).max()
    print(f"\nLinea base (siempre 'Joven'): Accuracy = {baseline:.4f}, F1 macro = {2*baseline/(1+baseline)/3:.4f}")

    # INCISO 2C - Comparacion de resultados

    print("\n--- COMPARACION DE ALGORITMOS ---")

    for metrica in metricas:
        mejor_algoritmo = promedios[metrica].idxmax()
        mejor_valor = promedios[metrica].max()

        print(
            f"Mejor algoritmo segun {metrica}: "
            f"{mejor_algoritmo} ({mejor_valor:.4f})"
        )

    # Grafico comparativo
    os.makedirs("output_images", exist_ok=True)

    promedios.plot(
        kind="bar",
        figsize=(10, 6),
        rot=0,
        edgecolor="black"
    )

    plt.title("Comparacion de metricas por algoritmo")
    plt.ylabel("Valor promedio")
    plt.xlabel("Algoritmo")
    plt.ylim(0, 1)
    plt.legend(title="Metricas")
    plt.tight_layout()
    plt.savefig("output_images/comparacion_algoritmos.png")
    plt.close()

    # Analisis por clase del mejor modelo de cada algoritmo (segun F1 macro)
    # cross_val_predict devuelve la prediccion de cada registro cuando estuvo en el fold de test
    print("\n--- ANALISIS POR CLASE DEL MEJOR MODELO DE CADA ALGORITMO ---")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, algoritmo in zip(axes, ["DecisionTree", "LogisticRegression"]):
        mejor = df_resultados[df_resultados["Algoritmo"] == algoritmo].iloc[0]
        n_conf = mejor["Configuracion"].split()[-1]
        prefijo = "DecisionTree" if algoritmo == "DecisionTree" else "LogReg"
        modelo = joblib.load(f"Abalone/models/{prefijo}_Conf_{n_conf}.pkl")
        y_pred = cross_val_predict(modelo, X, y, cv=cv_externo)

        print(f"\n{algoritmo} - {mejor['Configuracion']}")
        print(classification_report(y, y_pred, labels=CLASES, zero_division=0, digits=4))
        cm = confusion_matrix(y, y_pred, labels=CLASES)
        ConfusionMatrixDisplay(cm, display_labels=CLASES).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{algoritmo} ({mejor['Configuracion']})")
        ax.grid(False)

    plt.tight_layout()
    plt.savefig("output_images/matrices_confusion_clasificacion.png")
    plt.close()


if __name__ == '__main__':
    entrenar_y_evaluar()
