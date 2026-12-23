# Kvasir-v2 — Classificació d'imatges gastrointestinals

Cas Kaggle d'Aprenentatge Computacional (APC) · Universitat Autònoma de Barcelona · curs 2026/2027.

## Objectiu

Podem classificar una imatge endoscòpica en una de les vuit categories de Kvasir-v2? Comparem mètodes clàssics d'aprenentatge automàtic basats en característiques de color i textura amb una xarxa neuronal convolucional (CNN), i estudiem l'efecte del preprocessament sobre els resultats. La mètrica principal és el **F1-macro**, complementada amb accuracy, precision i recall macro.

## Dades

| Conjunt | Contingut | Descàrrega |
| --- | --- | --- |
| Kvasir-v2 | 8.000 imatges RGB, 1.000 per categoria; classificació multiclasse | [Kaggle](https://www.kaggle.com/datasets/plhalvorsen/kvasir-v2-a-gastrointestinal-tract-dataset) |
| Kvasir-SEG | 1.000 imatges de pòlips i màscares de segmentació corresponents | [Kaggle](https://www.kaggle.com/datasets/debeshjha1/kvasirseg) |

Categories de classificació: `dyed-lifted-polyps`, `dyed-resection-margins`, `esophagitis`, `normal-cecum`, `normal-pylorus`, `normal-z-line`, `polyps` i `ulcerative-colitis`.

El notebook d'instal·lació descarrega automàticament els datasets amb KaggleHub. No cal versionar les imatges: `data/` està exclòs de Git. Les màscares de píxels vàlids de Kvasir-v2, generades durant el preprocessament, **no són** les anotacions de pòlips de Kvasir-SEG. La descàrrega de Kvasir-SEG no implica que s'hagi entrenat o avaluat un model de segmentació.

<p align="center">
  <img src="docs/images/distribucio-classes.png" alt="Distribució de les vuit classes de Kvasir-v2" width="850">
</p>

*Figura 1. Distribució de les classes del conjunt de dades analitzat al [notebook 02](notebooks/02_deep_learning_cnn.ipynb).*

## Estructura i ordre d'execució

| Fitxer o directori | Funció |
| --- | --- |
| [requirements.txt](requirements.txt) | Dependències de Python |
| [preProcessing.py](preProcessing.py) | Preprocessament d'imatges endoscòpiques i generació de màscares de píxels vàlids |
| [00_instalation.ipynb](notebooks/00_instalation.ipynb) | Descàrrega, comprovació i preprocessament de les dades |
| [01_exploration.ipynb](notebooks/01_exploration.ipynb) | Extracció de característiques, exploració, baseline i models de ML |
| [Extractors](notebooks/) | Extractors de característiques utilitzats per ML |
| [02_deep_learning_cnn.ipynb](notebooks/02_deep_learning_cnn.ipynb) | Anàlisi de les dades, particions i CNN amb imatges originals i preprocessades |
| [03_resultats_i_conclusions.ipynb](notebooks/03_resultats_i_conclusions.ipynb) | Comparació amb prediccions alineades i conclusions |
| [splits/kvasir_v2_splits.csv](splits/kvasir_v2_splits.csv) | Manifest compartit amb identificadors, classes, hashes i particions |
| [results/](results/) | Historials, prediccions i resultats dels experiments |


## 1. Instal·lació

Cal disposar de Git, Python (es recomana 3.11 o 3.12 en un entorn net), connexió a Internet per a la primera descàrrega, espai lliure per a les dades i un editor de notebooks. La GPU és opcional però recomanable per a EasyOCR i PyTorch. Si el repositori és privat, cal tenir-hi accés.

```bash
git clone https://github.com/itsCarlosDev/kvasir-v2-gastrointestinal-classification.git
cd kvasir-v2-gastrointestinal-classification
python -m venv .venv
```

Activació a Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Activació a Linux/macOS:

```bash
source .venv/bin/activate
```

Instal·lació i comprovació de l'entorn (des de l'arrel):

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install jupyterlab
python -m pip check
python -m ipykernel install --user --name kvasir-apc --display-name "Python (Kvasir APC)"
python -c "import numpy, pandas, PIL, sklearn, skimage, cv2, kagglehub, easyocr, torch, torchvision; print('Imports OK'); print('CUDA:', torch.cuda.is_available())"
```

Si es necessita CUDA, instal·leu una parella compatible de PyTorch i torchvision seguint el [selector oficial](https://pytorch.org/get-started/locally/) per al vostre sistema. Amb CPU també es pot executar, però l'entrenament i l'OCR poden ser considerablement més lents. La primera execució d'EasyOCR pot descarregar pesos addicionals.

Per registrar les versions reals de l'entorn i el commit emprat:

```bash
git rev-parse HEAD
python --version
python -m pip freeze > environment-local.txt
```

Les dependències del repositori no estan fixades a versions exactes; el fitxer local anterior permet registrar l'entorn, però no garanteix resultats idèntics entre dispositius.

## 2. Descàrrega i preprocessament

Obriu els notebooks amb el directori de treball `notebooks/` (important perquè alguns fitxers utilitzen `Path.cwd().parent`):

```bash
cd notebooks
python -m jupyterlab
```

Seleccioneu el kernel **Python (Kvasir APC)** i executeu `00_instalation.ipynb` de principi a fi. També es pot utilitzar VS Code amb l'intèrpret de `.venv`, mantenint el mateix directori de treball.

El notebook crea aquesta estructura:

```text
data/
├── raw/               # 8 categories originals
├── preprocessed/      # imatges preprocessades en PNG
├── masks/             # màscares de píxels vàlids en PNG
└── segmentation/
    ├── images/        # Kvasir-SEG
    └── masks/         # anotacions de Kvasir-SEG
```

El preprocessament conserva les imatges originals i genera fitxers amb el mateix identificador (categoria i nom sense extensió). Es pot reprendre després d'una interrupció: el notebook omet les imatges amb la sortida i la màscara ja presents. Si es modifica l'algorisme de preprocessament, cal regenerar les sortides afectades i les característiques derivades.

### Exemples visuals del preprocessament

<details open>
<summary>Imatge original, preprocessada i màscara per a cada categoria</summary>

<p align="center">
  <img src="docs/images/preprocessament.png" alt="Comparació original, preprocessada i màscara de píxels vàlids de les vuit categories" width="650">
</p>

*Figura 2. Sortida real del [notebook 00](notebooks/00_instalation.ipynb), redimensionada per al README: una imatge per categoria. Les màscares indiquen píxels vàlids, no són anotacions de lesions.*

</details>

### Comprovació de dades

Executeu aquesta cel·la de Python des del directori `notebooks/` després de la instal·lació. No entrena models ni consulta prediccions del test.

```python
from pathlib import Path
from collections import Counter
import pandas as pd

root = Path.cwd().resolve().parent
data = root / "data"
exts = {".jpg", ".jpeg", ".png"}

def ids(folder):
    files = [p for p in folder.glob("*/*")
             if p.is_file() and p.suffix.lower() in exts]
    keys = [f"{p.parent.name}/{p.stem}" for p in files]
    assert len(keys) == len(set(keys)), "Identificadors duplicats"
    return set(keys)

raw = ids(data / "raw")
processed = ids(data / "preprocessed")
masks = ids(data / "masks")
assert len(raw) == 8000
assert len(Counter(k.split("/")[0] for k in raw)) == 8
assert set(Counter(k.split("/")[0] for k in raw).values()) == {1000}
assert raw == processed == masks

seg = data / "segmentation"
def stems(folder):
    return {p.stem for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in exts}
assert len(stems(seg / "images")) == 1000
assert stems(seg / "images") == stems(seg / "masks")

manifest = pd.read_csv(root / "splits" / "kvasir_v2_splits.csv")
assert len(manifest) == 7987
assert manifest["image_id"].is_unique
assert manifest["sha256"].is_unique
assert set(manifest["image_id"]) <= raw
assert set(manifest["split"]) == {"train", "val", "test"}
assert manifest["split"].value_counts().to_dict() == {
    "train": 4762, "val": 1589, "test": 1636
}
if "group_id" in manifest:
    assert manifest.groupby("group_id")["split"].nunique().max() == 1
print("OK: dades, màscares i particions")
```

## 3. Machine Learning

Executeu `01_exploration.ipynb` amb els fitxers d'extracció corresponents dins de `notebooks/`.

- RGB, HSV i HLS descriuen el color; LBP descriu la textura local.
- L'ampliació HOG descriu gradients orientats (324 valors per imatge, redimensionament a 128 × 128 amb padding, 9 orientacions). S'avaluen HOG i RGB + HOG, a més de les configuracions anteriors.
- La baseline és DummyClassifier. Es comparen models com Random Forest, Extra Trees, HistGradientBoosting, KNN, SVM i regressió logística segons les configuracions del notebook.
- L'escalat dels models que el necessiten s'inclou en pipelines; la cerca utilitza validació creuada estratificada i agrupada de cinc folds, amb llavor 42.
- `FORCE_RECOMPUTE = False` permet aprofitar els CSV de característiques quan són compatibles. Canvieu-lo a `True` si canvien les imatges o els extractors i la memòria cau no és vàlida.

**Protocol de l'experiment.** El quadern 01 cerca hiperparàmetres amb train + validació i avalua la SVM al test. Per reproduir només la comparació exploratòria, genereu les característiques i atureu-vos abans de l'avaluació del test. El quadern 03 reutilitza la memòria cau d'HSV i LBP i reajusta la SVM amb train. La validació ja ha influït en la configuració escollida.

### Prova ràpida dels extractors

Des de `notebooks/`, després de la descàrrega i el preprocessament:

```python
from pathlib import Path
import numpy as np
from features_rgb import extract_rgb_features
from features_hls import extract_hls_features
from features_hsv import extract_hsv_features
from features_lbp import extract_lbp_features

image = next((Path("../data/preprocessed")).glob("*/*.png"))
for fn in (extract_rgb_features, extract_hls_features,
           extract_hsv_features, extract_lbp_features):
    values = fn(image)
    assert values and np.isfinite(list(values.values())).all(), fn.__name__
    print(fn.__name__, len(values), "OK")
```

Per comprovar també l'extractor HOG:

```python
from features_hog import extract_hog_features
hog = extract_hog_features(image)
assert len(hog) == 324
assert np.isfinite(list(hog.values())).all()
print("HOG OK")
```

El notebook ha de comprovar també l'alineació dels identificadors, les classes i les files dels CSV abans de concatenar característiques.

## 4. Deep Learning

Executeu `02_deep_learning_cnn.ipynb` després de la instal·lació. Reutilitza el manifest compartit, valida els hashes i entrena dues variants de la mateixa CNN petita: imatges originals i imatges preprocessades.

Configuració: imatges RGB de 224 × 224 sense deformar la relació d'aspecte, padding negre, rotació de ±10 graus només a train, cinc èpoques, batch de 64, Adam amb learning rate de 0,001 i entropia creuada. La llavor és 42. CPU i CUDA poden produir petites diferències.

`REUTILITZAR_MODELS = True` carrega els pesos i historials de `results/cnn_classe/` si existeixen; en cas contrari els genera. No reutilitzeu els pesos d'altres arquitectures o experiments amb configuracions diferents. Mantingueu `AVALUAR_TEST = False` fins que el model final estigui decidit.

La cel·la d'exportació genera `results/prediccions_dl_val.csv` per a les dues variants de CNN.

### Mostres i interpretació de la CNN

<p align="center">
  <img src="docs/images/mostra-train.png" alt="Mostra d'imatges de la partició d'entrenament" width="760">
</p>

*Figura 3. Mostra del conjunt d'entrenament després de les transformacions del notebook 02.*

<p align="center">
  <img src="docs/images/filtres-vores.png" alt="Exemple de filtres de vores verticals i horitzontals" width="760">
</p>

*Figura 4. Exemple didàctic de convolució amb filtres de vores verticals i horitzontals; no correspon a una visualització del descriptor HOG.*

<p align="center">
  <img src="docs/images/filtres-cnn.png" alt="Filtres apresos i mapes d'activació de la primera capa convolucional" width="950">
</p>

*Figura 5. Filtres 3 × 3 apresos per la CNN preprocessada (fila superior) i mapes d'activació per a una imatge d'entrenament (fila inferior). Les figures 3–5 són sortides del [notebook 02](notebooks/02_deep_learning_cnn.ipynb), no mesures de rendiment.*

## 5. Comparació final i resultats

El manifest exclou duplicats exactes i imatges amb etiquetes contradictòries. De les 8.000 imatges originals se'n conserven 7.987:

| Partició | Imatges | Ús |
| --- | ---: | --- |
| Train | 4.762 | Ajust i cerca d'hiperparàmetres |
| Validació | 1.589 | Comparació final entre famílies de models |
| Test | 1.636 | Avaluació del model seleccionat |

### Comparació sobre les mateixes 1.589 imatges de validació

El [quadern 03](notebooks/03_resultats_i_conclusions.ipynb) compara les [prediccions de la SVM](results/prediccions_ml_val_reajust.csv) amb les [prediccions de les CNN](results/prediccions_dl_val.csv). Per reproduir el càlcul a partir de les imatges, executeu primer l'extracció del quadern 01, després l'exportació de validació del 02 i finalment el 03.

| Model | Imatges | Accuracy | F1-macro |
| --- | --- | ---: | ---: |
| SVM amb HSV + LBP | Preprocessades | 72,31 % | 71,92 % |
| CNN petita | Preprocessades | 71,81 % | 71,80 % |
| CNN petita | Originals | 70,74 % | 70,78 % |

El preprocessament millora el F1-macro de la CNN en 1,02 punts percentuals. La diferència de 0,12 punts entre la SVM i la CNN preprocessada és descriptiva perquè la cerca de la SVM ja havia utilitzat la validació.

### Model seleccionat i abast del test

El model final **de l'experiment clàssic** és la SVM amb HSV + LBP. Ajustada amb train + validació, va obtenir un **71,49 % de F1-macro** i un **71,52 % d'accuracy** al test. Es va consultar el test abans de triar entre famílies. No es va seleccionar un model final global ni es va avaluar la CNN al test.

En un [experiment separat](results/deep_learning/validation_results.csv), ResNet18 amb ajust fi sobre imatges preprocessades va registrar un F1 de **92,07 % en validació** a l'època 3. El resum només conté mètriques agregades. Sense prediccions individuals ni pesos de ResNet18 al repositori, no podem verificar l'alineació amb les 1.589 imatges ni incorporar-la a la taula anterior.

### Limitacions i proper experiment

- La CNN rep tota la imatge. La forma i la posició de les regions negres poden donar pistes sobre la classe. Cal comparar les prediccions amb i sense aquestes regions i mesurar el poder predictiu de les dimensions originals.
- Cal explorar per classe les distribucions de color, textura i gradients amb les dades d'entrenament.
- La validació encara millorava a la cinquena època. Cal ajustar la durada i la taxa d'aprenentatge dins de train, amb aturada anticipada.
- Per comparar les famílies, cal fixar les configuracions amb train, seleccionar un únic model segons el F1-macro de validació i avaluar-lo una sola vegada en un conjunt independent encara no consultat.

### Verificació de les prediccions

Aquesta comprovació es pot executar des de `notebooks/` amb els CSV del repositori, sense entrenar cap model.

```python
from pathlib import Path
import pandas as pd
root = Path.cwd().resolve().parent
manifest = pd.read_csv(root / "splits/kvasir_v2_splits.csv")
expected = manifest.loc[manifest.split == "val"].set_index("image_id")["class"]
for name in ("prediccions_ml_val_reajust.csv", "prediccions_dl_val.csv"):
    df = pd.read_csv(root / "results" / name)
    cols = ["model", "mode", "image_id", "y_true", "y_pred"]
    assert not df.empty and df[cols].notna().all().all(), name
    for (_, mode), group in df.groupby(["model", "mode"]):
        assert mode in ("raw", "preprocessed")
        assert group.image_id.is_unique
        assert set(group.image_id) == set(expected.index)
        assert group.set_index("image_id").loc[expected.index, "y_true"].eq(expected).all()
        assert group.y_pred.isin(manifest["class"].unique()).all()
    print(name, "OK")
```

## Reproductibilitat i limitacions

- Mantingueu la llavor 42 i el manifest compartit. No creeu particions independents per comparar models.
- L'ajust d'escaladors i hiperparàmetres s'ha de limitar a train; l'augmentació només a train. No utilitzeu el test per seleccionar models.
- El SHA-256 detecta duplicats exactes, però no necessàriament quasi duplicats o imatges recomprimides. No hi ha identificadors de pacient verificats, per la qual cosa no es garanteix independència per pacient.
- El test de proves anteriors de ML ja es va consultar. La partició actual és una avaluació interna, no una validació externa independent.
- Els resultats poden dependre del dispositiu, les versions de les llibreries, el padding i les característiques de captura. Es tracta d'un projecte acadèmic, no d'un sistema diagnòstic validat.

## Autoria i ús d'IA

Projecte de Carlos i François. L'historial de commits permet consultar les contribucions de cada membre.

**Ús documentat d'IA.** ChatGPT ha donat suport a la revisió del flux de reproducció, la redacció de la documentació i la preparació de comprovacions. Després del lliurament, Codex ha revisat els enllaços del README, ha contrastat els identificadors i les etiquetes amb el manifest i ha recalculat l'accuracy i el F1-macro de validació a partir dels CSV. Aquesta revisió no ha modificat els pesos, les particions ni les prediccions.
