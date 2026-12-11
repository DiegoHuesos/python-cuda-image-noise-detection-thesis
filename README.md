# Design and Implementation of an Image Noise Detection System Using a Parallel Clustering Algorithm

I developed this project for my 2024 Computer Engineering thesis at Instituto Tecnológico Autónomo de México (ITAM), advised by Dr. José Octavio Gutiérrez García. I studied how DBSCAN identifies noise in images and compared sequential, scikit-learn, and GPU-assisted implementations.

[Read the thesis PDF (Spanish)](thesis/image-noise-detection-thesis.pdf)

## Figures from the thesis

![Satellite image of a vessel alongside the DBSCAN output, with pixels labeled as outliers shown in black](docs/figures/dbscan-satellite-image.png)

**Figure 2.10.** DBSCAN groups pixels using color and position. Black pixels in the processed image are labeled as outliers, including pixels in the vessel and scattered pixels in the surrounding water. The experiment used `eps=0.5` and `minPts=50`. The original satellite image is credited to New Silk Road BRICS in reference 24. [Thesis figure](thesis/image-noise-detection-thesis.pdf#page=51)

![DBSCAN neighborhood diagram distinguishing core points, border points, and an outlier](docs/figures/dbscan-neighborhoods.png)

**Figure 2.1.** A core point has enough neighbors within radius ε. A border point is reachable from a core point and has too few neighbors to be core itself. An outlier falls outside the clusters. [Thesis figure](thesis/image-noise-detection-thesis.pdf#page=30)

## Research notebooks

| Notebook | What it covers |
| --- | --- |
| [DBSCAN applications](notebooks/Uso_Importancia_DBSCAN.ipynb) | Image examples and other applications of density-based clustering. |
| [Synthetic dataset generation](notebooks/Creacion_Datasets_Distintos_Tama%C3%B1os.ipynb) | Generates datasets of different sizes and searches for DBSCAN parameters. |
| [scikit-learn baseline](notebooks/Experimentacion_Sklearn_DBSCAN.ipynb) | Runs scikit-learn DBSCAN on the benchmark datasets. |
| [Sequential DBSCAN](notebooks/Implementacion_Experimentacion_Serial_DBSCAN.ipynb) | Implements neighborhood search, core point detection, and cluster expansion. |
| [Parallel DBSCAN](notebooks/Implementacion_Experimentacion_Paralela_DBSCAN.ipynb) | Uses Numba CUDA to compute neighborhoods on the GPU and expands clusters on the CPU. |
| [Precomputed distances](notebooks/Experimentacion_Distancias_Precomputadas_Sklearn.ipynb) | Tests scikit-learn DBSCAN with distances computed on the GPU. |
| [Results analysis](notebooks/Analisis_Resultados_DBSCAN.ipynb) | Loads benchmark outputs and compares execution time and resource use. |

## Reproducing the experiments

The notebooks use Python and Jupyter or Google Colab. The CPU notebooks use packages such as NumPy, pandas, scikit-learn, Matplotlib, and Pillow. GPU benchmarks use Numba CUDA and NVML and need a compatible NVIDIA GPU and CUDA environment.

The dataset-generation notebook can create synthetic inputs. The original image examples also expect `breast_cancer_mammogram.jpg`, `navy_vessel.png`, and `crater.csv`, which are not included. The results notebook expects JSON files with dataset labels and historical measurements, including runs on NVIDIA T4 and V100 GPUs. Those JSON files are not included, so reproducing the full analysis requires regenerating the benchmark outputs or obtaining the original files.
