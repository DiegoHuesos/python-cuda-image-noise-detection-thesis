# Design and Implementation of an Image Noise Detection System Using a Parallel Clustering Algorithm

I developed this project for my 2024 Computer Engineering thesis at Instituto Tecnológico Autónomo de México (ITAM), advised by Dr. José Octavio Gutiérrez García. I studied how DBSCAN identifies noise in images and compared sequential, scikit-learn, and GPU-assisted implementations.

[Read the thesis PDF (Spanish)](thesis/image-noise-detection-thesis.pdf)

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
