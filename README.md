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

*Figura 1. Distribució de les classes del conjunt de dades analitzat al [notebook 03](notebooks/03_deep_learning_cnn.ipynb).*

## Estructura i ordre d'execució

| Fitxer o directori | Funció |
| --- | --- |
| [requirements.txt](requirements.txt) | Dependències de Python |
| [preProcessing.py](preProcessing.py) | Preprocessament d'imatges endoscòpiques i generació de màscares de píxels vàlids |
| [00_instalation.ipynb](notebooks/00_instalation.ipynb) | Descàrrega, comprovació i preprocessament de les dades |
| [01_exploration.ipynb](notebooks/01_exploration.ipynb) | Extracció de característiques, exploració, baseline i models de ML |
| `notebooks/features_*.py` | Extractors de característiques utilitzats per ML |
| [03_deep_learning_cnn.ipynb](notebooks/03_deep_learning_cnn.ipynb) | Anàlisi de les dades, particions i CNN amb imatges originals i preprocessades |
| [05_resultats_i_conclusions.ipynb](notebooks/05_resultats_i_conclusions.ipynb) | Comparació amb prediccions alineades i conclusions |
| [splits/kvasir_v2_splits.csv](splits/kvasir_v2_splits.csv) | Manifest compartit amb identificadors, classes, hashes i particions |
| `results/` | Historials, prediccions i resultats dels experiments |
| [APC_Cas_Kaggle_2026_v2.ipynb](notebooks/APC_Cas_Kaggle_2026_v2.ipynb) | Enunciat docent de referència |

`02_models.ipynb` correspon a proves anteriors i no és necessari per al flux principal.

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
- L'ampliació HOG descriu gradients orientats (324 valors per imatge, redimensionament a 128 × 128 amb padding, 9 orientacions). Quan estigui integrada, s'avaluen HOG i RGB + HOG, a més de les configuracions anteriors.
- La baseline és DummyClassifier. Es comparen models com Random Forest, Extra Trees, HistGradientBoosting, KNN, SVM i regressió logística segons les configuracions del notebook.
- L'escalat dels models que el necessiten s'inclou en pipelines; la cerca utilitza validació creuada estratificada i agrupada de cinc folds, amb llavor 42.
- `FORCE_RECOMPUTE = False` permet aprofitar els CSV de característiques quan són compatibles. Canvieu-lo a `True` si canvien les imatges o els extractors i la memòria cau no és vàlida.

**Important per a la reproducció de la comparació final:** la versió de ML anterior a la integració HOG busca hiperparàmetres amb train+val i avalua el seu model al test. Això és un protocol diferent del notebook 05. Per obtenir una comparació ML/DL honesta, la versió final de ML ha de fer la cerca només amb train, predir val amb l'estimador ajustat només a train i exportar aquestes prediccions. No executeu les cel·les d'avaluació del test de ML abans de seleccionar el guanyador global. Comproveu que el directori d'entrada correspon a `data/preprocessed/` (o a `data/raw/` si es fa explícitament l'experiment original); les versions antigues que recorren directament `data/` no són compatibles amb l'estructura actual.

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

Quan `features_hog.py` estigui integrat, executeu també:

```python
from features_hog import extract_hog_features
hog = extract_hog_features(image)
assert len(hog) == 324
assert np.isfinite(list(hog.values())).all()
print("HOG OK")
```

El notebook ha de comprovar també l'alineació dels identificadors, les classes i les files dels CSV abans de concatenar característiques.

## 4. Deep Learning

Executeu `03_deep_learning_cnn.ipynb` després de la instal·lació. Reutilitza el manifest compartit, valida els hashes i entrena dues variants de la mateixa CNN petita: imatges originals i imatges preprocessades.

Configuració: imatges RGB de 224 × 224 sense deformar la relació d'aspecte, padding negre, rotació de ±10 graus només a train, cinc èpoques, batch de 64, Adam amb learning rate de 0,001 i entropia creuada. La llavor és 42. CPU i CUDA poden produir petites diferències.

`REUTILITZAR_MODELS = True` carrega els pesos i historials de `results/cnn_classe/` si existeixen; en cas contrari els genera. No reutilitzeu els pesos d'altres arquitectures o experiments amb configuracions diferents. Mantingueu `AVALUAR_TEST = False` fins que el model final estigui decidit.

La cel·la d'exportació genera `results/prediccions_dl_val.csv` per a les dues variants de CNN.

### Mostres i interpretació de la CNN

<p align="center">
  <img src="docs/images/mostra-train.png" alt="Mostra d'imatges de la partició d'entrenament" width="760">
</p>

*Figura 3. Mostra del conjunt d'entrenament després de les transformacions del notebook 03.*

<p align="center">
  <img src="docs/images/filtres-vores.png" alt="Exemple de filtres de vores verticals i horitzontals" width="760">
</p>

*Figura 4. Exemple didàctic de convolució amb filtres de vores verticals i horitzontals; no correspon a una visualització del descriptor HOG.*

<p align="center">
  <img src="docs/images/filtres-cnn.png" alt="Filtres apresos i mapes d'activació de la primera capa convolucional" width="950">
</p>

*Figura 5. Filtres 3 × 3 apresos per la CNN preprocessada (fila superior) i mapes d'activació per a una imatge d'entrenament (fila inferior). Les figures 3–5 són sortides del [notebook 03](notebooks/03_deep_learning_cnn.ipynb), no mesures de rendiment.*

## 5. Comparació final i resultats

El manifest exclou duplicats exactes i imatges amb etiquetes contradictòries. De les 8.000 imatges originals se'n conserven 7.987:

| Partició | Imatges | Ús |
| --- | ---: | --- |
| Train | 4.762 | Ajust i cerca d'hiperparàmetres |
| Validació | 1.589 | Comparació final entre famílies de models |
| Test | 1.636 | Avaluació del model seleccionat |

Per a la comparació, el notebook 05 requereix `results/prediccions_ml_val.csv` i `results/prediccions_dl_val.csv`. Cada fitxer ha de contenir `model, mode, image_id, y_true, y_pred`; `mode` és `raw` o `preprocessed`. Cada combinació de model i mode ha de tenir exactament els identificadors i etiquetes de validació del manifest.

Executeu primer la part de validació de ML i CNN; després `05_resultats_i_conclusions.ipynb`. Seleccioneu el model amb F1-macro de validació més alt (resoleu qualsevol empat abans de consultar el test). Només aleshores executeu l'avaluació del test del model guanyador al notebook corresponent. Exporteu `results/prediccions_final_test.csv` amb les columnes anteriors i `tipus` (`ML` o `DL`) i torneu a executar el notebook 05 per llegir els resultats. El notebook 05 no entrena models i indica explícitament si falten prediccions.

### Resultats registrats

Resultats de validació de l'execució original de classe, documentats al notebook 03 (no són mètriques del test):

| Model | Accuracy | F1-macro |
| --- | ---: | ---: |
| CNN original | 70,93 % | 70,97 % |
| CNN preprocessada | 71,93 % | 71,88 % |

En aquest experiment, el preprocessament millora el F1-macro de validació en 0,91 punts percentuals. No demostra que la millora es generalitzi a altres dades.

La comparació global de ML i DL, els resultats de HOG i les mètriques del test final s'han d'obtenir dels CSV i notebooks de l'execució definitiva. No es declara un model guanyador sense aquests resultats. A la revisió del repositori del 13/12/2026, els tres fitxers de prediccions finals encara no estaven disponibles a GitHub.

### Verificació de les prediccions

El notebook 05 incorpora asserts sobre identificadors únics, correspondència de les etiquetes reals amb el manifest, cobertura exacta de cada partició i classes de predicció vàlides. La prova següent comprova que els dos CSV de validació s'han generat i que cada model cobreix la mateixa partició:

```python
from pathlib import Path
import pandas as pd
root = Path.cwd().resolve().parent
manifest = pd.read_csv(root / "splits/kvasir_v2_splits.csv")
expected = manifest.loc[manifest.split == "val"].set_index("image_id")["class"]
for name in ("prediccions_ml_val.csv", "prediccions_dl_val.csv"):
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

## Reproductibilitat, limitacions i entrega

- Mantingueu la llavor 42 i el manifest compartit. No creeu particions independents per comparar models.
- L'ajust d'escaladors i hiperparàmetres s'ha de limitar a train; l'augmentació només a train. No utilitzeu el test per seleccionar models.
- El SHA-256 detecta duplicats exactes, però no necessàriament quasi duplicats o imatges recomprimides. No hi ha identificadors de pacient verificats, per la qual cosa no es garanteix independència per pacient.
- El test de proves anteriors de ML ja es va consultar. La partició actual és una avaluació interna, no una validació externa independent.
- Els resultats poden dependre del dispositiu, les versions de les llibreries, el padding i les característiques de captura. Es tracta d'un projecte acadèmic, no d'un sistema diagnòstic validat.
- Abans del lliurament, comproveu des d'un clon net que les cel·les es poden executar en l'ordre indicat, conserveu els resultats reals, i verifiqueu que l'usuari docent `silvanasp` té accés al repositori si és privat.

## Autoria i ús d'IA

Projecte de Carlos i François. L'historial de commits permet consultar les contribucions de cada membre. S'ha utilitzat ChatGPT com a suport per a la revisió i documentació del flux de reproducció i la preparació de comprovacions. Cal completar aquesta declaració amb les altres eines d'IA i els usos reals que hagin fet els membres de l'equip, tal com demana l'enunciat.
