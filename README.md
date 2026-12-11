# Design and Implementation of an Image Noise Detection System Using a Parallel Clustering Algorithm

I developed this project for my 2024 Computer Engineering thesis at Instituto Tecnológico Autónomo de México (ITAM), advised by Dr. José Octavio Gutiérrez García. I investigated whether moving DBSCAN’s distance and neighborhood calculations to a GPU could speed up clustering for image noise detection.

I defended the thesis on July 4, 2024, during my professional examination as part of the requirements for a bachelor’s degree in Computer Engineering. The examination committee consisted of Mtro. Rafael Gamboa, Dr. Edgar Francisco Román, and Dr. José Octavio Gutiérrez García.

[Read the thesis PDF (Spanish)](thesis/image-noise-detection-thesis.pdf)

## Thesis summary

DBSCAN groups points in dense regions and labels points outside those groups as noise. In the RGB image example, each pixel becomes a point described by its color and position. The implementation study compares a sequential DBSCAN implementation, a GPU-assisted implementation, and standard scikit-learn DBSCAN. A separate experiment supplies GPU-computed distances to scikit-learn.

The GPU accelerated pairwise distance calculations, but standard scikit-learn on the CPU was the fastest end-to-end DBSCAN implementation in the study. The thesis attributes much of that advantage to indexed neighbor search and optimized CPU code. [Thesis conclusions](thesis/image-noise-detection-thesis.pdf#page=129)

## Parallel neighborhood search

The CUDA kernel evaluates point pairs in parallel and records whether each pair falls within the neighborhood threshold. Atomic additions accumulate the neighbor counts used to identify core points. Cluster expansion then runs on the CPU. The neighborhood test, counts, and index sets can be written compactly as follows.

$$
A_{ij} = \mathbf{1}\{\lVert x_i-x_j\rVert_2 < \varepsilon\},
\qquad c_i = \sum_j A_{ij},
\qquad N_i = \{j : A_{ij}=1\}.
$$

- **Equations 3.1 and 3.3** show the Boolean neighborhood matrix and the distance test behind it. [Equation 3.1](thesis/image-noise-detection-thesis.pdf#page=60) · [Equation 3.3](thesis/image-noise-detection-thesis.pdf#page=65)
- **Equations 3.4–3.6** illustrate how Boolean entries are summed into neighbor counts. **Equation 3.7** shows the sets of neighbor indices used for cluster expansion. [Equations 3.4–3.6](thesis/image-noise-detection-thesis.pdf#page=66) · [Equation 3.7](thesis/image-noise-detection-thesis.pdf#page=67)
- **Equation 3.8** shows the numeric distance matrix used in a separate scikit-learn experiment with precomputed distances. [Equation 3.8](thesis/image-noise-detection-thesis.pdf#page=75)

## Benchmark design and results

I used synthetic two-dimensional datasets of increasing size to measure how runtime changes with the number of points. Figure 4.2 shows a subset of those inputs. Figure 5.2 compares the two custom implementations, while the thesis conclusions also consider the standard scikit-learn baseline.

![Scatter plots of the synthetic benchmark datasets from 35,000 to 40,000 points](docs/figures/synthetic-datasets.png)

**Figure 4.2.** Synthetic datasets with 35,000 to 40,000 points used in the benchmark. [Thesis, p. 86](thesis/image-noise-detection-thesis.pdf#page=100)

![Runtime comparison of sequential and parallel DBSCAN with polynomial trend lines](docs/figures/runtime-comparison.png)

**Figure 5.2.** Measured runtimes for the custom sequential and GPU-assisted DBSCAN implementations across dataset sizes, with polynomial fits. [Thesis, p. 92](thesis/image-noise-detection-thesis.pdf#page=106)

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
