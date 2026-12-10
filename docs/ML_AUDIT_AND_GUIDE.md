# Auditoría y experimentación de Machine Learning

## Diagnóstico observado

La auditoría se ejecutó sobre `data/` (excluida de Git por `.gitignore`), no solo sobre los CSV de características.

| Hallazgo | Observación |
|---|---|
| Dataset | 8.000 imágenes, en `data/versions/1/<clase>/<clase>/`. |
| Clases | 8 categorías gastrointestinales de Kvasir; 1.000 imágenes por clase antes de depurar duplicados. |
| Formato | 8.000 JPEG. No se encontraron imágenes corruptas. |
| Dimensiones | 6 tamaños: 720×576 (5.137), 1280×1024 (2.122), 1920×1072 (734), 1350×1064 (3), 1350×1080 (3) y 576×576 (1). |
| Bytes por imagen | Mínimo 35.379; mediana 193.537,5; máximo 1.128.062 bytes; total 2.522.481.791 bytes. |
| Duplicados exactos | 12 grupos SHA-256; 11 grupos repiten la misma etiqueta y un grupo tiene la misma imagen etiquetada como `dyed-lifted-polyps` y `dyed-resection-margins`. |
| Trazabilidad clínica | No se encontró un identificador de paciente/vídeo/procedimiento en los artefactos disponibles. Los nombres UUID no demuestran independencia clínica. |

Las categorías no son ocho subtipos histológicos de pólipos: incluyen zonas normales (`normal-cecum`, `normal-pylorus`, `normal-z-line`), esofagitis y colitis ulcerosa. `polyps`, `dyed-lifted-polyps` y `dyed-resection-margins` son solo tres de las ocho clases. Por ello, las conclusiones de este dataset no deben presentarse como clasificación de subtipos histológicos.

### Código existente

- `notebooks/01_exploration.ipynb` carga características RGB/HLS/HSV y usa `DummyClassifier`, `RandomForestClassifier`, KNN y SVM. El split es `train_test_split(..., stratify=y)` por imagen; los mismos ejemplos de test se reutilizan para comparar muchos modelos y espacios de color, sin CV ni grupos.
- La evaluación del notebook imprime Accuracy, Precision macro, Recall macro y F1 macro. No informa especificidad, MCC, kappa, ROC/PR, intervalos de confianza ni tiempos.
- `notebooks/rgb_features.csv` y `notebooks/hls_features.csv` tienen 8.000 filas balanceadas, sin rutas duplicadas en sus tablas; representan estadísticas globales por imagen, no píxeles, contornos ni segmentaciones.
- `notebooks/features_hsv.py` y `notebooks/features_hls.py` calculan estadísticas de canal y un promedio circular de Hue. `notebooks/image_processing.py` no implementa procesamiento (`pass`) y no se modifica.
- `notebooks/02_models.ipynb` no contiene un flujo ejecutable completo y guarda una salida de error `NameError: matriz is not defined`.
- `requirements.txt` incluye NumPy, Pillow, OpenCV, pandas y scikit-learn, pero no PyTorch, scikit-image, XGBoost, LightGBM ni CatBoost. No se han añadido dependencias.

## Diseño experimental añadido

- `src/split_dataset.py` produce el contrato `metadata/splits.csv` (`image_path,class_name,split`) y también `image_inventory.csv`, `excluded_images.csv`, `dataset_audit.json` y `class_names.json`. Las rutas son relativas a `data/`; el orden de las ocho clases es fijo según `docs/CONTRATOS.md`.
- La auditoría calcula SHA-256, valida decodificación con Pillow, conserva una sola copia canónica de cada duplicado con etiqueta coincidente y excluye todas las copias con etiquetas incompatibles. El split es 80/20 aproximado con `StratifiedGroupKFold`, semilla 42. No sobrescribe un split ya publicado salvo con `--force`.
- Si se dispone de trazabilidad externa, `--groups-csv` acepta columnas `image_path,group_id`. Los grupos clínicos se unen a los grupos de hashes. Sin ese CSV solo se evita fuga por duplicados byte a byte; no se puede afirmar separación por paciente ni por procedimiento, y tampoco se detectan duplicados visuales casi idénticos.
- `src/features_experimental.py` calcula representaciones fijas: estadísticas e histogramas RGB, HSV (Hue circular), LAB, textura LBP uniforme y GLCM de 16 niveles en cuatro direcciones, más HOG y densidad Canny. Se comparan RGB/HSV/LAB individualmente, `color`, `texture`, `shape`, y las cuatro combinaciones solicitadas (`color_texture`, `color_shape`, `texture_shape`, `all`).
- No se calcula área, perímetro, circularidad ni relación de aspecto: no hay máscaras fiables de pólipos. HOG/Canny son descriptores de gradientes/bordes de la imagen completa, no la forma de una lesión segmentada. Los resultados dependen del encuadre y pueden explotar iluminación, fondos o artefactos.
- `src/ml_models_experimental.py` ofrece Dummy, Random Forest, Extra Trees, KNN, SVM lineal, SVM RBF, regresión logística, Gradient Boosting, HistGradientBoosting, GaussianNB y MLP. Las búsquedas tienen presupuestos acotados; XGBoost/LightGBM/CatBoost se omiten porque no están instalados y añaden dependencias redundantes para un primer análisis.
- Escalado va dentro del `Pipeline` y cada transformación aprendida ocurre dentro de los folds. Se selecciona por F1 macro de CV agrupada y se guarda el gap train/CV para detectar sobreajuste. Los modelos de árboles no escalan. RBF-SVM y MLP son opcionales por coste.
- `src/ml_evaluation.py` calcula Accuracy, balanced accuracy, precision/recall/F1 macro y ponderados, sensibilidad, especificidad, MCC, kappa, reporte por clase, matriz de confusión, ROC OvR y Average Precision por clase si hay scores. Añade bootstrap estratificado para intervalos al evaluar el modelo congelado y una función McNemar exacta para dos predicciones pareadas.
- `predict_proba` y `decision_function` se reportan como puntuaciones no calibradas. No se emiten porcentajes de confianza clínica. DeLong no se implementa: no es el análisis apropiado para comparar simultáneamente este caso multiclase y no se deben seleccionar modelos en test.

## Uso

Desde la carpeta del proyecto `kvasir-v2-gastrointestinal-classification`:

1. Crear el inventario y fijar el split una sola vez:

   ```text
   python -m src.split_dataset
   ```

   Para grupos externos, prepara `metadata/groups.csv` con `image_path,group_id` y pasa `--groups-csv metadata/groups.csv`. Si ya existe el split, el comando se detiene para evitar reasignarlo; `--force` es una acción explícita que debe acordarse con el equipo.

2. Ejecutar pruebas sintéticas rápidas:

   ```text
   python -m unittest discover -s tests -v
   ```

3. Hacer primero una comprobación acotada sobre train real (12 ejemplos por clase; nunca usa filas test):

   ```text
   python -m src.run_experiments --smoke --output-dir results/classical_ml_smoke
   ```

   Esta ejecución **no es un benchmark**. El modo smoke no se puede usar para evaluar el test.

4. Ejecutar la comparación acotada sobre todo train. Ejemplo conservador que evita los candidatos más costosos:

   ```text
   python -m src.run_experiments \
     --models Dummy,RandomForest,ExtraTrees,LinearSVM,LogisticRegression,GaussianNB \
     --representations color_rgb,color_hsv,color_lab,color,texture,shape,color_texture,color_shape,texture_shape,all \
     --folds 3 --search-iterations 3 --seed 42
   ```

   `--models all` incluye RBF-SVM, boosting y MLP; pruébalos en una segunda tanda si el tiempo lo permite. `--diagnostics` (cuando esté habilitado en el comando) genera curvas de aprendizaje/validación agrupadas usando solo train.

5. Inspeccionar `results/classical_ml/cv_results.csv`, `cv_results_detail.csv`, `cv_model_comparison.png`, `cv_fit_time.png`, `selected_model.json` y `run_config.json`. F1 macro es el criterio de selección, con balanced accuracy como desempate; la desviación entre folds no es una prueba de significación.

6. Solo tras revisar y congelar explícitamente la selección CV completa, ejecutar el test una vez:

   ```text
   python -m src.run_experiments --mode final-test --confirm-final-test
   ```

   El flujo rechaza manifiestos cambiados y selecciones smoke, crea `results/classical_ml/final_test/` y se niega a sobrescribir resultados de test existentes. Las imágenes de test solo se leen en esta fase. Se guardan métricas, intervalos bootstrap, matriz/curvas, errores CSV y un mosaico de errores.

## Recomendación y límites

1. Mantener el benchmark actual como preliminar: el dataset de imágenes sin el preprocesamiento final no justifica una conclusión clínica.
2. Priorizar una comparación controlada de color (RGB/HSV/LAB), textura (LBP/GLCM) y bordes (HOG/Canny), además de sus combinaciones. No se puede afirmar antes de los resultados que forma/textura superan al color.
3. Recuperar primero los identificadores de paciente/procedimiento para hacer CV y test realmente independientes a nivel clínico. Considerar búsqueda de duplicados casi idénticos y revisar visualmente la clase conflictiva.
4. Para DL, 8.000 imágenes (1.000/clase) justifican probar transfer learning antes que entrenar una CNN desde cero. El entorno observado tiene una GTX 1650 de 4 GB y no dispone de PyTorch; ResNet-18 preentrenada es el punto de partida más razonable cuando esté disponible la fase DL del equipo. Congelar inicialmente el backbone, usar augmentations moderadas y validación por grupos; batch pequeño a 224 px. EfficientNet/MobileNet pueden ser comparaciones posteriores, no una primera dependencia nueva.
5. No se han ejecutado las búsquedas completas ni la evaluación final del test en esta entrega. No hay una tabla de rendimiento real del nuevo pipeline todavía y no se recomienda un ganador hasta disponer de CV completa y, al final, de un único test congelado.