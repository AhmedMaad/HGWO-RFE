\# HGWO-RFE: Hybrid Grey Wolf Optimizer with Red Fox Exploration



\*\*Author:\*\* Ahmed Atef  

\*\*Language:\*\* Kotlin  

\*\*Research Domain:\*\* Medical Machine Learning / Feature Selection



<!-- Abstract will be added following completion of the research paper. -->



\## Overview



HGWO-RFE is a hybrid metaheuristic feature selection algorithm that combines the Grey Wolf Optimizer (GWO) with a Red Fox Exploration (RFE) mechanism.



The proposed approach aims to improve the balance between exploration and exploitation during the optimization process. It maintains GWO as its primary optimization mechanism while introducing a Red Fox-inspired exploration operator to help the population discover new regions of the search space and reduce the risk of premature convergence.



The proposed algorithm is evaluated using the Wisconsin Diagnostic Breast Cancer (WDBC) dataset, with a K-Nearest Neighbors (KNN) classifier serving as the wrapper-based evaluation method.



\## Proposed Methodology



\### Hybrid Optimization Mechanism



HGWO-RFE combines two optimization mechanisms using a probabilistic selection strategy:



\- \*\*65% GWO:\*\* Wolves update their positions according to the three leading solutions (Alpha, Beta, and Delta), following the standard Grey Wolf Optimizer mathematical model.

\- \*\*35% Red Fox Exploration:\*\* Wolves independently explore new regions using a randomized movement mechanism inspired by the foraging behavior of red foxes.



The selection is performed independently for each wolf during every iteration.



\### Red Fox Exploration



The Red Fox exploration operator updates the position of a wolf using:



\\\[

x\_d^{new}=x\_d+r\_1(x\_{rand}-x\_d)\\cos(2\\pi r\_2)

\\]



Where:



\- \\(x\_d\\): Current position of the wolf in dimension \\(d\\).

\- \\(x\_{rand}\\): Randomly generated destination within the search space.

\- \\(r\_1\\): Random influence factor in \\((-1,1)\\).

\- \\(r\_2\\): Random value in \\(\[0,1)\\).



Unlike GWO, this operator does not depend on the positions of the Alpha, Beta, or Delta wolves.



\### GWO Optimization



The GWO component follows the traditional hunting mechanism, using the three best solutions to guide the remaining wolves.



The convergence parameter decreases throughout the optimization process:



\\\[

a=2-\\frac{2t}{T}

\\]



Where \\(t\\) represents the current iteration and \\(T\\) represents the maximum number of iterations.



The updated wolf position is calculated using the average of the three candidate positions generated from the Alpha, Beta, and Delta wolves.



\### Binary Feature Selection



Each wolf represents a continuous solution vector containing 30 dimensions.



The continuous positions are converted into binary feature-selection decisions using a threshold of 0.5:



\- Position greater than 0.5: Feature selected (1).

\- Position less than or equal to 0.5: Feature not selected (0).



Solutions are constrained to the search boundaries \\(\[0,1]\\).



\## Fitness Function



The proposed model uses a wrapper-based feature selection approach, where KNN evaluates each candidate feature subset using 10-fold cross-validation.



The fitness function is defined as:



\\\[

Fitness=0.99\\times ErrorRate+0.01\\times FeatureRatio

\\]



Where:



\\\[

FeatureRatio=\\frac{NumberOfSelectedFeatures}{30}

\\]



The error rate represents the classification error obtained through cross-validation, while the feature ratio penalizes unnecessarily large feature subsets.



The optimization process aims to minimize both classification error and the number of selected features.



\## Dataset



The proposed HGWO-RFE model is evaluated using the Wisconsin Diagnostic Breast Cancer (WDBC) dataset.



| Characteristic | Description |

|---|---|

| Dataset | WDBC |

| Total samples | 569 |

| Features | 30 |

| Classes | 2 |

| Malignant samples | 212 |

| Benign samples | 357 |



The dataset contains numerical measurements extracted from breast tumor cell nuclei.



The classification labels are encoded as follows:



\- Malignant (M): 1

\- Benign (B): 0



Dataset source: \[UCI Machine Learning Repository – WDBC](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic).



\## Experimental Configuration



The following parameters are used in the experiments:



| Parameter | Value |

|---|---:|

| Population size | 50 |

| Maximum iterations | 100 |

| Independent runs | 30 |

| Cross-validation folds | 10 |

| GWO probability | 65% |

| Red Fox probability | 35% |

| KNN neighbors (k) | 3 |

| Feature selection threshold | 0.5 |

| Error rate weight | 0.99 |

| Feature ratio weight | 0.01 |



Each independent run generates a new randomized 10-fold partition, which is reused throughout that run's optimization and final evaluation.



\## Experimental Results



The following results represent the mean performance across 30 independent runs, as reported in the research thesis.



| Metric | Mean Result |

|---|---:|

| Accuracy | 94.79% |

| Precision | 94.74% |

| Recall | 91.08% |

| Selected features | 3.8 / 30 |



The proposed model demonstrates its ability to reduce the original feature set while maintaining competitive classification performance.



The experiments indicate that the feature selection process reduces the average number of features from 30 to 3.8.



\### Comparison with Existing Methods



The research also compares HGWO-RFE with existing feature selection approaches, including:



\- Two-phase Mutation Grey Wolf Optimizer (TMGWO).

\- Improved Salp Swarm Algorithm (ISSA).

\- Bare Bones Particle Swarm Optimization (BBPSO).



The comparison uses previously published results reported in the thesis and is therefore indicative rather than a direct reproduction under identical experimental conditions.



\## Project Structure



```text

HGWO-RFE/

│

├── src/

│   ├── main.kt       # HGWO-RFE optimization algorithm

│   ├── Dataset.kt    # Dataset loading and feature encoding

│   ├── KNN.kt        # KNN classifier and cross-validation

│   └── Metrics.kt    # Classification evaluation metrics

│

├── data.csv          # WDBC dataset

├── .gitignore

└── README.md

```



\## Requirements



\- Kotlin 2.2 or compatible Kotlin/JVM compiler.

\- JDK compatible with the JVM 1.8 bytecode target.

\- IntelliJ IDEA or another Kotlin-compatible development environment.



The implementation uses Kotlin and Java standard libraries without requiring external machine learning dependencies.



\## Running the Project



1\. Clone the repository:



```bash

git clone https://github.com/AhmedMaad/HGWO-RFE.git

```



2\. Open the project using IntelliJ IDEA.



3\. Ensure that `data.csv` is available in the project working directory.



4\. Run `main.kt`.



The program executes 30 independent optimization runs and prints the accuracy, precision, recall, and selected feature count for each run, followed by their mean values.



Alternatively, with the Kotlin command-line compiler installed:



```bash

kotlinc src/\*.kt -include-runtime -d hgwo-rfe.jar

java -jar hgwo-rfe.jar

```



\## Experimental Limitations



The following limitations should be considered when interpreting the reported results:



\- The KNN classifier uses a fixed number of neighbors (\\(k=3\\)) without automated hyperparameter tuning.

\- The same cross-validation folds are used during feature selection and final evaluation, which may result in slightly optimistic performance estimates.

\- The wrapper-based fitness evaluation introduces computational overhead because KNN is evaluated repeatedly throughout the optimization process.

\- The comparison with TMGWO, ISSA, and BBPSO relies on previously published results rather than independent re-implementations.



\## Citation



If you use HGWO-RFE in your research, please cite this repository:



```bibtex

@software{atef\_hgwo\_rfe,

&#x20; author = {Ahmed Atef},

&#x20; title = {HGWO-RFE: Hybrid Grey Wolf Optimizer

&#x20;          with Red Fox Exploration},

&#x20; year = {2026},

&#x20; url = {https://github.com/AhmedMaad/HGWO-RFE}

}

```



An official research paper citation will be provided following publication.



\## License



License information will be added once the repository license is selected.



