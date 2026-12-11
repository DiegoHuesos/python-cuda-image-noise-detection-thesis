# Design and Implementation of an Image Noise Detection System Using a Parallel Clustering Algorithm

I developed this project for my 2024 Computer Engineering thesis at Instituto Tecnológico Autónomo de México (ITAM), advised by Dr. José Octavio Gutiérrez García. I studied how DBSCAN identifies noise in images and compared sequential, scikit-learn, and GPU-assisted implementations.

[Read the thesis PDF (Spanish)](thesis/image-noise-detection-thesis.pdf)

## Clustering example

![Scatter plot of DBSCAN clusters in the crater dataset](docs/figures/crater-clusters.png)

**Figure 2.6.** DBSCAN groups the crater dataset with `eps = 0.5` and `minPts = 4`. [Thesis, p. 27](thesis/image-noise-detection-thesis.pdf#page=41)

## Parallel neighborhood search

The GPU evaluates point pairs in parallel. Each pair produces a Boolean neighborhood entry, and atomic additions accumulate the neighbor counts used to identify core points. In compact notation, with the distance threshold written as in the thesis:

$$
A_{ij} = \mathbf{1}\{\lVert x_i-x_j\rVert_2 < \varepsilon\},
\qquad c_i = \sum_j A_{ij},
\qquad N_i = \{j : A_{ij}=1\}.
$$

- **Equations 3.1 and 3.3** show the Boolean neighborhood matrix and the distance test behind it. [Equation 3.1](thesis/image-noise-detection-thesis.pdf#page=60) · [Equation 3.3](thesis/image-noise-detection-thesis.pdf#page=65)
- **Equations 3.4–3.6** illustrate how Boolean entries are summed into neighbor counts. **Equation 3.7** shows the sets of neighbor indices used for cluster expansion. [Equations 3.4–3.6](thesis/image-noise-detection-thesis.pdf#page=66) · [Equation 3.7](thesis/image-noise-detection-thesis.pdf#page=67)
- **Equation 3.8** shows the numeric distance matrix used in a separate scikit-learn experiment with precomputed distances. [Equation 3.8](thesis/image-noise-detection-thesis.pdf#page=75)

## Benchmark inputs and results

![Scatter plots of the synthetic benchmark datasets from 35,000 to 40,000 points](docs/figures/synthetic-datasets.png)

**Figure 4.2.** Synthetic datasets with 35,000 to 40,000 points used in the benchmark. [Thesis, p. 86](thesis/image-noise-detection-thesis.pdf#page=100)

![Runtime comparison of sequential and parallel DBSCAN with polynomial trend lines](docs/figures/runtime-comparison.png)

**Figure 5.2.** Measured runtimes for the sequential and parallel implementations across dataset sizes, with polynomial fits. These are the results reported in the thesis. [Thesis, p. 92](thesis/image-noise-detection-thesis.pdf#page=106)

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
