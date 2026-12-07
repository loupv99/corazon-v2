# PROYECTO — medir el índice cardiotorácico como el radiólogo

[![tests](https://github.com/loupv99/corazon-v2/actions/workflows/tests.yml/badge.svg)](https://github.com/loupv99/corazon-v2/actions/workflows/tests.yml)

## In English: Corazón v2 for the AI for Medicine hackathon

<img src="app/logo.svg" width="96" alt="Corazón logo: heart width over thoracic width">

**What it does.** A U-Net outlines the lungs and heart on a frontal chest radiograph and measures the
**cardiothoracic ratio (CTR)**, the number clinicians already use to suspect cardiomegaly (CTR > 0.50). It runs
entirely in the browser, on a phone, and the image never leaves the device:
**https://loupv99.github.io/corazon-v2/?lang=en** (try *Open example*, or *DICOM* to get centimetres).

**The problem and who has it.** Peru has 495 radiologists for more than 35 million people, and Lima concentrates
54.8% of radiologists and imaging technologists (Health Ministry human-resources observatory, as reported by
Panamericana TV, 2025). The national telehealth network already links 3 072 facilities and moves images (MINSA via
Panamericana TV, 2026): the film can travel, but nobody reads it. The general practitioner reads it alone.

**Why measure instead of classify.** A black-box classifier
gives a probability; a measurement gives the clinician two borders and a diameter they can see, check and drag.
I tested whether that trade is worth it, and report where it is not.

Built on my MIA-203 course project (UNI FIIS); the U-Net code comes from a course exercise.

### Evaluation (held-out, in clinical units)

| Question | Data | Result |
|---|---|---|
| Does the CTR agree with humans? | 147 SCR radiographs with radiologist-drawn contours, never used for training | Mean absolute CTR error **0.012** (95% CI 0.011 to 0.014); bias −0.007; 95% limits of agreement **−0.039 to +0.025**; ICC 0.945 (app model) |
| Same clinical decision (CTR > 0.50)? | same 147 | **94%** of radiographs (95% CI 90 to 97%; 9 flips, all with CTR between 0.46 and 0.53) |
| Detecting cardiomegaly with the CTR | official NIH ChestX-ray14 test set, 2 354 radiographs | Sensitivity **0.906** (95% CI 0.887 to 0.923), specificity 0.527 (0.499 to 0.552) at the fixed clinical cut-off 0.50, never tuned on test data |
| Detector vs black box | official NIH ChestX-ray14 test set, 2 354 radiographs, patient-level split, 3 seeds | ResNet-50 AUC **0.892** vs CTR **0.814**: the black box wins on AUC |
| AP projection bias | same test set | AP magnification inflates the CTR; a logistic regression with the view raised AP specificity from 0.356 to 0.619 |
| Phone photos of the film | 300 photos of 100 radiographs, 2 phones | Both lose 0.02 to 0.03 AUC; the CTR flipped its decision in 4.7 to 8.3% of films vs 8.3 to 13.3% for the ResNet-50 |

**Reproduce it in 30 seconds, CPU only:**
[`notebooks/04_reproduce_evaluation.ipynb`](notebooks/04_reproduce_evaluation.ipynb)
([open in Colab](https://colab.research.google.com/github/loupv99/corazon-v2/blob/main/notebooks/04_reproduce_evaluation.ipynb)).
It recomputes the agreement table for all 9 U-Net runs from the per-image files in `results/kaggle-v2/runs/*/ict_scr.csv`,
checks it against the committed table, and adds bootstrap 95% CIs (2 000 resamples, seed 0), the out-of-sample grey-zone
check and the per-1 000 counts below. Only `numpy`, `pandas` and `matplotlib` are needed. Full retraining: notebooks 01 and 02 (Kaggle GPU); PyTorch weights for all 15 runs
(with SHA256 sums) are available on request. The app's U-Net is in the repo as ONNX (`app/modelo/unet.onnx`).

### The grey zone: uncertainty shown where the decision is made

From the limits of agreement above, if the app measures a CTR between **0.46 and 0.53**, the human CTR could fall on
either side of 0.50. In that zone the app says so (*"the automatic measurement cannot decide"*), shades the scale and
writes it into the report text; once the clinician corrects the borders the warning goes away. On the 147 SCR images
all 9 decision flips fall inside the zone and none outside. Because that is in-sample, I also fitted the limits on a
random half and tested on the other half, 1 000 times: the zone caught **99.5%** of the decision flips (4 517 of 4 539).

**Per 1 000 NIH test films** (app model; this subset is 45% cardiomegaly, so a real clinic would see other counts):
**500** flagged, **356** sent to a human (grey zone), **144** cleared. Cardiomegaly wrongly cleared: **6.4 per 1 000
films** (15 of 1 069 cases). Films without cardiomegaly flagged: 155 per 1 000. One film in three needs a human look,
and the zone handles measurement error, **not** the AP bias or NIH label noise (specificity stays low).

**The same zone on an external test set it never saw.** The limits were derived from the 147 SCR images and applied
unchanged to the 2 354 NIH test films. When the app commits to a decision (outside the zone) on a **PA** film:
sensitivity **0.981** (95% CI 0.966 to 0.994), specificity **0.701** (0.653 to 0.749), negative predictive value
0.975 (0.953 to 0.992), with 36% of PA films sent to a human. On AP films sensitivity stays at 0.982 but specificity
falls to 0.254 (0.209 to 0.298): the AP warning matters. NIH labels are text-mined, so these are approximate
(notebook 04, section 6b).

### How to run

* **The app:** open https://loupv99.github.io/corazon-v2/?lang=en (nothing to install). Locally: `cd app` and
  `python -m http.server`, then open `http://localhost:8000` (it must be served, not opened as a file).
  After the first visit online, a service worker (`app/sw.js`) keeps the page, the 31 MB model, ONNX Runtime and the
  examples on the device, so it **works offline**; the footer says so only once everything is stored, and shows the
  time the network took on that device (about 1.7 s on a laptop CPU; phone time not yet measured).
* **The evaluation:** notebook 04 above (CPU, about 30 s).
* **Training from scratch:** `pip install -r requirements.txt`, then notebooks 01 and 02 on Kaggle (T4 GPU, Internet on,
  datasets listed in the first cell). Seeds 0, 1, 2 and every hyperparameter are saved in each run's `args`.
  Unit tests: `pytest` (also run by GitHub Actions on every push).

### Attribution

* **Data:** NIH ChestX-ray14 (Wang et al., CVPR 2017); CheXmask automatic masks (Gaggion et al., Scientific Data 2024,
  PhysioNet, CC BY 4.0); SCR human contours (van Ginneken et al., Medical Image Analysis 2006; Zenodo 7056076, CC BY 4.0)
  on JSRT radiographs (Shiraishi et al., AJR 2000), cleaned copy from Kaggle `raddar/nodules-in-chest-xrays-jsrt`
  (license of that copy to be confirmed).
* **Models and methods:** U-Net architecture (Ronneberger et al., 2015), implementation reused from an earlier
  course exercise; ResNet-50 (He et al., 2016) with torchvision ImageNet weights; Grad-CAM (Selvaraju et al., 2017);
  ICC (McGraw and Wong, 1996); Bland-Altman (1986); ArUco markers for the phone photos (Garrido-Jurado et al., 2014).
* **Code I did not write:** PyTorch, torchvision, NumPy, pandas, scikit-learn, OpenCV, Pillow, ONNX; in the app,
  ONNX Runtime Web 1.20.1 and dicom-parser 1.8.21 (jsDelivr CDN) and the IBM Plex fonts (Google Fonts).
  Full references in `refs.bib`.

### Who benefits, and who could be harmed

* **Benefits:** a general practitioner in a hospital without a radiologist, who gets a number with visible borders to
  check, in centimetres when the DICOM has pixel spacing, without uploading patient images anywhere.
* **Could be harmed:** patients imaged **AP** (bedridden, ICU): the heart looks larger, so false "cardiomegaly" is
  frequent (specificity 0.36 on AP films in the NIH test set). The app warns on AP, but a clinician who ignores it would
  over-call. Also anyone whose film is cropped, tilted or low contrast: the quality detector flags these, it does not fix them.
* **Not for:** replacing the radiologist's report, children, or lateral films. It is not a medical device.

### Limitations

Training labels are automatic (CheXmask) and NIH labels are text-mined, so the NIH AUC has a noisy ceiling. The human
reference (SCR/JSRT) is 147 films from a public Japanese database (JSRT); no Peruvian hospital data was used. No prospective
or clinician-in-the-loop study has been done.

### With another month

1. Measure agreement on Peruvian films read by local radiologists (the real target population).
2. Correct AP magnification inside the app instead of only warning.
3. A small reader study: GPs with vs without the app on the same films.

### AI use

Claude Code (Anthropic) helped build the web app, the logo, the English README and the reproduction notebook; the
model, data, training, experiments and results are my own work.

---

**Pruebas:** `pytest` corre en GitHub Actions en cada push. Comprueba el cálculo del ICT (`src/ctr.py`) y el Dice
(`src/metrics.py`) con máscaras artificiales cuyo resultado se conoce de antemano (`tests/`).

Proyecto final de MIA-203 Redes Neuronales y Aprendizaje Profundo (UNI FIIS, 2026-II).

**App en línea:** https://loupv99.github.io/corazon-v2/ (rama `gh-pages`; la imagen no sale del dispositivo).

**Pesos de PyTorch:** disponibles a pedido (abrir un issue en este repo). Son las 15 corridas del
proyecto (U-Net E1a, E1b y E1c; ResNet-50 E2 y E4; semillas 0, 1 y 2) con `SHA256SUMS.txt`. Los mejores modelos son la
U-Net `E1b_debil_rca07_s1.pt` (Dice de validación 0,9596; la de la app) y la ResNet-50 `E2_resnet_paap_s0.pt` (la de la
figura de Grad-CAM). Cada archivo trae `model` (state_dict), `args` y `epoch`:

```python
ck = torch.load("E1b_debil_rca07_s1.pt", map_location="cpu")
unet = UNet(in_ch=1, n_out=3, base=32, depth=4); unet.load_state_dict(ck["model"])          # src/unet.py
ck = torch.load("E2_resnet_paap_s0.pt", map_location="cpu")
resnet = build_model("resnet50", pretrained=False); resnet.load_state_dict(ck["model"])     # src/classifier.py
```

Una U-Net segmenta pulmones y corazón en la radiografía de tórax y, con esos contornos, se calcula el índice
cardiotorácico (ICT). Se compara con una CNN de caja negra (ResNet-50) para detectar cardiomegalia, usando etiquetas
débiles (CheXmask) y doradas (SCR), y se mide la robustez a la proyección AP y a fotos tomadas con celular.

**Resultados:** día 1 en Kaggle ([results/kaggle-v1/](results/kaggle-v1/LEEME.md)); día 2 (notebook 02,
[results/kaggle-v2/](results/kaggle-v2/LEEME.md)): E1–E4 con 3 semillas. E5 (fotos con celular): 300 fotos de 100
placas con 2 celulares ([results/e5/](results/e5/LEEME.md)). E6 ([results/e6/](results/e6/LEEME.md)) y app web
([app/](app/LEEME.md)). Pesos de PyTorch a pedido; evaluación reproducible en el notebook 04.

## Estructura

```
src/
  nih.py           subconjunto de ChestX-ray14 y partición por paciente
  chexmask.py      máscaras débiles (RLE de CheXmask)
  scr.py           contornos humanos de SCR (etiqueta dorada) sobre radiografías JSRT limpias
  prepare_data.py  arma todos los arrays de entrenamiento (una sola vez)
  ctr.py           índice cardiotorácico: ICT, MRD, MLD, ID (y en cm)
  unet.py          U-Net (reutilizada de un ejercicio previo del curso)
  dataset.py · losses.py · metrics.py · train_seg.py
  classifier.py    ResNet-50 preentrenada (caja negra), E2 y E4
  gradcam.py       Grad-CAM con hooks + energía del mapa dentro del corazón
  analisis.py      tablas E1 (semillas), E2, E3 (ICC, Bland-Altman), E4 (por vista, fuga de vista, Grad-CAM)
  fotos.py         E5: elegir 100 placas, mostrarlas con marcas ArUco, enderezar las fotos, degradaciones sintéticas
  e5.py            E5: ICT y ResNet sobre fotos y sintéticas frente a la original (CPU)
  e6.py            E6: el lado derecho del ICT (MRD) en fracción del tórax y en cm, en aciertos y errores
  exportar_onnx.py U-Net -> ONNX para la app, con verificación contra PyTorch
  calidad.py       detector de baja calidad de la app: umbrales calibrados con las placas y fotos de E5
  dicom.py         placas de ejemplo -> DICOM (captura secundaria) con proyección y tamaño de píxel, para la app
app/               app web: mide el ICT en el navegador (ver app/LEEME.md)
refs.bib           referencias completas
notebooks/
  01_kaggle_datos_y_unet.ipynb   día 1 en Kaggle ("Save & Run All", laptop apagada)
  02_kaggle_semillas_resnet_gradcam.ipynb   día 2: usa el Output del día 1, las dos GPU en paralelo
  03_kaggle_seleccion_fotos.ipynb           E5: saca las 100 radiografías originales (sin GPU)
data/README.md     cómo obtener cada fuente de datos (no se suben datos)
results/           tablas y figuras
run_all.sh         todos los comandos en orden
```

## Datos

Ver [data/README.md](data/README.md). Resumen: NIH ChestX-ray14 (imágenes y etiquetas), CheXmask (máscaras
débiles, CC BY 4.0), SCR (contornos humanos, CC BY 4.0) y radiografías JSRT limpias.

## Reproducir

1. **Kaggle** (recomendado): abrir
   `notebooks/01_kaggle_datos_y_unet.ipynb`, seguir las instrucciones de la primera celda y "Save & Run All".
2. **Local / Colab:** `pip install -r requirements.txt` y seguir `run_all.sh`.

Pruebas sin GPU: `python -m src.ctr` (caso con respuesta conocida) y `python -m src.unet` (formas de salida).

## Semillas y hardware

Semilla 0 por defecto (`--seed`). Cada corrida guarda en `runs/<run>/results.json` la GPU usada y los minutos de
entrenamiento.

## Atribución de datos

- NIH ChestX-ray14: https://nihcc.app.box.com/v/ChestXray-NIHCC · Wang et al., CVPR 2017 · proveedor: NIH Clinical
  Center.
- CheXmask: Gaggion et al., Scientific Data 2024, doi 10.1038/s41597-024-03358-1 (CC BY 4.0).
- SCR: van Ginneken et al., Medical Image Analysis 2006 · Zenodo 7056076 (CC BY 4.0).
- JSRT: Shiraishi et al., AJR 2000.
