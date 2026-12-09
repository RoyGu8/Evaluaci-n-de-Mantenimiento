# Sistema Inteligente de Evaluación de Mantenimiento Preventivo en Fresadoras Industriales CNC

**Autor:** Roy Gustavo Narvaez Aruquipa · **Asignatura:** Tecnologías Emergentes I (Unidad 4: Fundamentos de Machine Learning)

Proyecto académico completo desarrollado bajo la metodología **CRISP-ML(Q)** con **Python**, **Scikit-learn** y **Streamlit**, utilizando exclusivamente el conjunto de datos real **AI4I 2020 Predictive Maintenance Dataset** (UCI Machine Learning Repository) para estimar el riesgo de falla y orientar decisiones de mantenimiento preventivo.

---

## 1. Estructura del proyecto y explicación de cada módulo

```text
PROYECTO FINAL DE MACHINE LEARNING/
├── .streamlit/
│   └── config.toml                # Tema visual claro y configuración del servidor Streamlit
├── assets/
│   ├── curvas_roc_pr.png          # Curvas ROC y Precision-Recall en prueba
│   ├── eda_correlacion.png        # Matriz de correlación de Pearson
│   ├── eda_distribucion_fallas.png# Distribución de clases y tasa de fallas por Type
│   ├── eda_sensores_por_falla.png # Boxplots de sensores según ocurrencia de falla
│   ├── importancia_variables.png  # Importancia relativa de variables del bosque
│   ├── matriz_confusion.png       # Matriz de confusión en conjunto de prueba (20%)
│   ├── metricas_evaluacion.png    # Comparación CV (desbalance) y métricas finales
│   └── resultados_modelo.json     # Métricas reales, parámetros y casos verificados
├── data/
│   └── ai4i2020.csv               # Dataset original UCI (10.000 registros x 14 columnas)
├── pages/
│   ├── problema_datos.py          # Página 2: Problema, diccionario de variables, EDA
│   ├── preparacion.py             # Página 3: Limpieza, selección, OneHotEncoder y split
│   ├── modelo.py                  # Página 4: Random Forest, hiperparámetros y CV
│   ├── evaluacion.py              # Página 5: Métricas reales, matriz de confusión y curvas
│   ├── probar_modelo.py           # Página 6: Evaluación del estado operativo y recomendación de mantenimiento
│   └── monitoreo.py               # Página 7: Data/Concept Drift, reentrenamiento y ética
├── app.py                         # Página 1 (Inicio) y navegación multipágina
├── entrenamiento.py               # Pipeline completo de auditoría, EDA, entrenamiento y exportación
├── modelo_fallas.pkl              # Pipeline entrenado (ColumnTransformer + RandomForestClassifier)
├── requirements.txt               # Dependencias del proyecto
├── utils.py                       # Funciones compartidas, CSS responsivo y carga cacheada
└── README.md                      # Documentación técnica, CRISP-ML(Q) y guía de despliegue
```

### Cómo funciona cada parte del código

1. **`entrenamiento.py`:**
   - Carga `data/ai4i2020.csv` y audita dimensiones (`10.000 × 14`), nulos (`0`) y duplicados (`0`).
   - Genera las gráficas exploratorias en `assets/`.
   - Selecciona únicamente las 6 variables predictoras (`Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`) y la variable objetivo `Machine failure`, excluyendo `UDI`, `Product ID`, `TWF`, `HDF`, `PWF`, `OSF` y `RNF` para evitar fuga de información.
   - Divide los datos en 80 % entrenamiento (`8.000`) y 20 % prueba (`2.000`) con `random_state=42` y `stratify=y`.
   - Construye un `Pipeline` con `ColumnTransformer` (`OneHotEncoder(handle_unknown="ignore")` para `Type` y `passthrough` para las 5 numéricas) y `RandomForestClassifier(n_estimators=300, class_weight="balanced", min_samples_leaf=2, random_state=42, n_jobs=-1)`.
   - Compara mediante validación cruzada estratificada (5 folds en entrenamiento) el modelo base sin balanceo frente al modelo balanceado, entrena el pipeline final y evalúa sobre el 20 % reservado de prueba.
   - Serializa el pipeline en `modelo_fallas.pkl` con `joblib`, verifica los 3 casos de prueba reales y guarda todas las métricas exactas en `assets/resultados_modelo.json`.
2. **`utils.py`:** centraliza las rutas, el orden exacto de columnas (`FEATURE_COLUMNS`), la carga cacheada (`@st.cache_resource` / `@st.cache_data`), los estilos CSS responsivos y `build_prediction_input(...)` para garantizar coherencia exacta entre entrenamiento e inferencia web.
3. **`app.py` y `pages/*.py`:** implementan la aplicación web multipágina mediante `st.navigation`, mostrando las 7 secciones solicitadas y consumiendo únicamente datos, gráficos y modelo reales.

---

## 2. Documentación de las seis fases CRISP-ML(Q)

| Fase | Actividades realizadas | Control de calidad (Q) |
| :--- | :--- | :--- |
| **1. Comprensión del negocio y de los datos** | Definición del objetivo de mantenimiento predictivo, descarga del dataset oficial AI4I 2020 (`10.000` registros, `14` columnas), análisis del desequilibrio (`96,61 %` normal vs `3,39 %` fallas) y diccionario de variables. | Se verificó la integridad exacta del archivo original `ai4i2020.csv` (10.000 filas y 14 columnas) y la alineación del objetivo binario con la exclusión de variables posteriores a la falla. |
| **2. Preparación de los datos** | Revisión de valores faltantes (`0`) y duplicados (`0`), selección de las 6 entradas operativas, codificación de `Type` mediante `OneHotEncoder` y división estratificada 80/20 (`random_state=42`). | Se comprobó que el conjunto de entrenamiento (`8.000`) y prueba (`2.000`) mantienen exactamente la proporción de fallas (`3,39 %` y `3,40 %`) sin presencia de identificadores ni fuga de datos. |
| **3. Modelado** | Entrenamiento de `RandomForestClassifier` dentro de un `Pipeline` de Scikit-learn usando `class_weight="balanced"` y `min_samples_leaf=2` para atender el desbalance de clases. | Se validó mediante validación cruzada estratificada de 5 pliegues en entrenamiento que el balanceo de clases elevó el Recall de fallas de `48,72 %` a `74,53 %` sin tocar el conjunto de prueba. |
| **4. Evaluación** | Cálculo real sobre los `2.000` registros de prueba: Accuracy `97,40 %`, Precision (falla) `58,89 %`, Recall (falla) `77,94 %`, F1-score (falla) `67,09 %`, ROC-AUC `0,9620` y matriz de confusión (`VN=1895, FP=37, FN=15, TP=53`). | Se verificó la reproducibilidad de todas las métricas y gráficos evaluando directamente el artefacto `modelo_fallas.pkl` recargado desde disco sobre la partición de prueba aislada. |
| **5. Despliegue** | Desarrollo de la aplicación web en Streamlit con navegación en 7 secciones, formulario **"Evaluación del estado operativo de la maquinaria"**, cálculo real del riesgo estimado de falla, sección **"Recomendación de mantenimiento"** por niveles (elevado, moderado, bajo) y 3 casos reales precargados. | Se comprobó mediante pruebas funcionales que `modelo_fallas.pkl` carga correctamente y recibe exactamente las 6 columnas en el mismo orden del entrenamiento, traduciendo sin alteraciones su estimación real de riesgo en recomendaciones de mantenimiento preventivo. |
| **6. Monitoreo y mantenimiento** | Definición de indicadores de deriva (*Data/Concept Drift* con PSI/KS y Recall operativo), umbrales de reentrenamiento, riesgos éticos (automatización ciega, uso punitivo) y medidas de confiabilidad (*Human-in-the-loop*). | Se verificó la existencia de criterios cuantitativos documentados de alerta temprana y reentrenamiento junto con controles humanos obligatorios antes de ejecutar acciones correctivas. |

---

## 3. Resultados reales obtenidos en prueba (2.000 registros)

- **Accuracy:** `97,40 %`
- **Precision (clase falla = 1):** `58,89 %`
- **Recall (clase falla = 1):** `77,94 %` (`53` fallas detectadas de `68` reales)
- **F1-score (clase falla = 1):** `67,09 %`
- **ROC-AUC:** `0,9620` | **PR-AUC:** `0,7595`
- **Matriz de confusión:** `VN = 1.895`, `FP = 37`, `FN = 15`, `VP = 53`

---

## 4. Instrucciones para ejecutar localmente

1. **Instalar dependencias** (idealmente dentro de un entorno virtual):
   ```bash
   pip install -r requirements.txt
   ```
2. *(Opcional)* **Reejecutar el entrenamiento** para regenerar `modelo_fallas.pkl`, métricas y gráficos:
   ```bash
   python entrenamiento.py
   ```
3. **Iniciar la aplicación web Streamlit:**
   ```bash
   streamlit run app.py
   ```
4. Abrir en el navegador la URL local indicada en consola (por defecto `http://localhost:8501`).

---

## 5. Instrucciones para publicar en línea (Streamlit Community Cloud)

1. Sube toda la carpeta del proyecto (incluyendo `app.py`, `utils.py`, `entrenamiento.py`, `modelo_fallas.pkl`, `requirements.txt`, `data/ai4i2020.csv`, `pages/`, `assets/` y `.streamlit/config.toml`) a un repositorio en **GitHub**.
2. Ingresa a [https://share.streamlit.io](https://share.streamlit.io) e inicia sesión con tu cuenta de GitHub.
3. Haz clic en **Create app** → **Yup, I have an app**.
4. Selecciona tu repositorio, la rama principal (`main`) y establece como archivo principal **`app.py`**.
5. Presiona **Deploy**. Streamlit Cloud instalará automáticamente `requirements.txt` y publicará la aplicación con una URL pública compartible para tu presentación académica.
