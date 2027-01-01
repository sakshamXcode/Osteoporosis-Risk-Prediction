<img src=".github/banner.webp" alt="Osteoporosis risk prediction" width="100%">

# Osteoporosis Risk Prediction Using Machine Learning

## Project Overview

This repository contains a comprehensive study on **Osteoporosis Risk Prediction Using Multiple Machine Learning Techniques**. The research aims to identify individuals at high risk of osteoporosis using a range of classification models, supporting early intervention and improved patient care. Osteoporosis—a major public health concern—leads to fragile bones and increased fracture risks, particularly in aging populations. By leveraging data-driven techniques, this study seeks to enhance predictive accuracy and provide healthcare professionals with reliable diagnostic tools.

**Key Findings:**
- **Gradient Boosting** emerged as the best-performing model with an accuracy of **90.81%**, a precision of **0.94**, a recall of **0.84**, and an F1-score of **0.88**.
- **Decision Tree** showed an accuracy of **82.65%**, with a precision of **0.85**, a recall of **0.87**, and an F1-score of **0.86**.
- **Random Forest** achieved an accuracy of **84.69%**, with a precision of **0.88**, a recall of **0.75**, and an F1-score of **0.81**.
- **Support Vector Machine (SVM)** had an accuracy of **84.69%**, with a precision of **0.78**, a recall of **0.98**, and an F1-score of **0.87**.
- **Naive Bayes** demonstrated an accuracy of **84.18%**, with a precision of **0.92**, a recall of **0.75**, and an F1-score of **0.83**.
- **Logistic Regression** performed with an accuracy of **80.10%**, a precision of **0.83**, a recall of **0.76**, and an F1-score of **0.79**.
- The research demonstrates that ensemble techniques, particularly Gradient Boosting, significantly improve diagnostic precision for osteoporosis risk while maintaining a balanced recall and F1-score.

## See it at work

<picture><source media="(max-width: 600px) and (prefers-reduced-motion: reduce)" srcset=".github/film-phone-still.webp"><source media="(prefers-reduced-motion: reduce)" srcset=".github/film-still.webp"><source media="(max-width: 600px)" srcset=".github/film-phone.webp"><img src=".github/film.webp" width="100%" alt="Osteoporosis risk. What: A study in one notebook: six models learn from the same 1,958 people and are compared on people they never saw. Why: Weak bones are often found only when one breaks. Age and habits say something earlier. How: 1. Look at the people first. 1,958 people. Each square asks: do these two things go together? 2. Let six models learn from them. This is one of them, a decision tree: every box is a yes or no question. 3. Test them on people they never saw. The higher the line, the better. Purple wins: gradient boosting, 0.92 of 1. 4. Ask what mattered most. Age, by far. Everything else is small next to it."></picture>

## Who it is for

<picture><source media="(max-width: 600px)" srcset=".github/use-phone.svg"><img src=".github/use.svg" width="100%" alt="Who it is for. A student of machine learning who wants to see six models judged by the same rules. Somebody who reads medical studies and wants to look behind the number. A developer who needs a clean example of training and testing."></picture>

## How it works

Six models, the same patients, one fair comparison.

<picture><source media="(max-width: 600px)" srcset=".github/flow-phone.svg"><img src=".github/flow.svg" width="100%" alt="How Osteoporosis risk works: 1,958 people, then Clean it, then Hold back a fifth, then Train six models, then Compare, then Gradient boosting, then The paper. One example, 1,958 people, one question: 1. 1,958 people: age, hormones, family, calcium and more. 2. “Yes” and “No” become 1 and 0. Gaps go out. 3. 1,566 people to learn from, 392 to be tested on. 4. Six models learn from the same people. 5. All six answer for the 392 they never saw. 6. Gradient boosting is best: 0.92 of 1 on the ROC curve. 7. What mattered most was age. The paper explains why."></picture>

<details><summary>The same steps in words, with the files that do them</summary>

1. **1,958 people.** Age, hormones, family, calcium and more. <sub>data</sub> [`osteoporosis.csv`](dataset/osteoporosis.csv)
2. **Clean it.** Words become numbers, gaps go out. <sub>Notebook</sub> [`Osteoporosis_RISK_PREDICTION.ipynb`](notebook/Osteoporosis_RISK_PREDICTION.ipynb)
3. **Hold back a fifth.** 80% to learn, 20% to test. <sub>Notebook</sub> [`Osteoporosis_RISK_PREDICTION.ipynb`](notebook/Osteoporosis_RISK_PREDICTION.ipynb)
4. **Train six models.** From logistic regression to boosting. <sub>Models</sub> [`Osteoporosis_RISK_PREDICTION.ipynb`](notebook/Osteoporosis_RISK_PREDICTION.ipynb)
5. **Compare.** Accuracy, ROC and precision curves. <sub>check</sub> [`Osteoporosis_RISK_PREDICTION.ipynb`](notebook/Osteoporosis_RISK_PREDICTION.ipynb)
6. **Gradient boosting.** Best with 90.81% accuracy. <sub>Result</sub> [`Osteoporosis-Risk-Prediction-Paper.pdf`](docs/Osteoporosis-Risk-Prediction-Paper.pdf)
7. **The paper.** Method and numbers to read. <sub>Paper</sub> [`Osteoporosis-Risk-Prediction-Paper.pdf`](docs/Osteoporosis-Risk-Prediction-Paper.pdf)

</details>

## Repository Structure

- **/docs**  
  - Contains the research paper (`Osteoporosis-Risk-Prediction-Paper.pdf`) and any supplementary documentation regarding methodology, literature review, and detailed results.
- **/data**  
  - Includes the dataset (`osteoporosis.csv`) sourced from Kaggle. This dataset comprises 1,958 patient records (979 with osteoporosis and 979 without) featuring important attributes such as Age, Gender, Hormonal Changes, Family History, and Calcium Intake.
- **/notebooks**  
  - Contains the Jupyter Notebook (`Osteoporosis_RISK_PREDICTION.ipynb`) used for data preprocessing, model training, evaluation, and visualization.
- **README.md**  
  - This file provides an overview of the project, installation instructions, methodology summary, and citation details.

## Installation and Usage Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/Osteoporosis-Risk-Prediction.git
cd Osteoporosis-Risk-Prediction
```

### 2. Create and Activate a Virtual Environment
```bash
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
Ensure you have Python 3.12+ installed. Then run:
```bash
pip install -r requirements.txt
```
*The `requirements.txt` file includes all necessary libraries such as Scikit-learn, Pandas, Matplotlib, Seaborn, and NumPy.*

### 4. Run the Notebook
Launch Jupyter Notebook to explore the analysis and reproduce the results:
```bash
jupyter notebook notebooks/Osteoporosis_RISK_PREDICTION.ipynb
```

## Methodology and Results Summary

### Methodology

#### Dataset:
- The study uses a Kaggle dataset containing 1,958 patient records with equal representation of osteoporotic and non-osteoporotic cases.
- Features include Age, Gender, Hormonal Changes, Family History, Physical Activity, and Calcium Intake.
- The data underwent thorough preprocessing (handling missing values, encoding categorical data, and feature selection).

#### Machine Learning Models Evaluated:
- **Logistic Regression:** A baseline model for binary classification.
- **Decision Tree Classifier:** Provides interpretability but is prone to overfitting.
- **Random Forest Classifier:** An ensemble method reducing overfitting by aggregating multiple trees.
- **Gradient Boosting:** Achieved the highest accuracy by iteratively correcting errors from previous models.
- **Support Vector Machine (SVM):** Effective in high-dimensional spaces, though dependent on kernel selection.
- **Naive Bayes:** A probabilistic approach that offers fast predictions but assumes feature independence.

#### Evaluation Metrics:
- Models were evaluated using Accuracy, Precision, Recall, F1-score, and AUC-ROC.
- Gradient Boosting achieved a **90.81%** accuracy, **0.94** precision, **0.84** recall and **0.88** F1-Score proving its effectiveness in capturing complex data patterns. For AUC-ROC,  High discriminatory power with clear separation between classes was observed. 
- The model's ability to balance recall and precision makes it a strong candidate for accurate osteoporosis risk prediction.
- Comparative evaluations demonstrated the robustness of ensemble methods, with Gradient Boosting showing the best trade-off between false positives and false negatives.

## Results
- **Gradient Boosting** emerged as the top-performing model with a **90.81%** accuracy.
- While models like Support Vector Machine (SVM) and Random Forest also performed well with accuracy scores of 84.69%, Gradient Boosting maintained a stronger balance between recall and precision
- Visual comparisons of the confusion matrix, ROC curves, and precision-recall curves are included in the notebook to provide an in-depth view of model performance.
- Further insights into feature importance and model decision-making are available in the research paper, offering valuable perspectives on the factors contributing to osteoporosis risk.

## Citation and Acknowledgements

### Citation
If you use or refer to this work, please cite it as follows:
```arduino
Singh, S. (2025). Osteoporosis Risk Prediction Using Multiple Machine Learning Techniques. GitHub Repository. https://github.com/yourusername/Osteoporosis-Risk-Prediction
```

### Acknowledgements
- **Data Source:**  
  - Dataset obtained from Kaggle.
- **References:**  
  - This research builds upon numerous studies in the field of machine learning and healthcare diagnostics. Please refer to the `Osteoporosis-Risk-Prediction-Paper.pdf` for detailed references.
- **Contributors:**  
  - Thanks to all my mentor, colleagues, and the faculty members of my college KIIT that supported this research.

## License Information

- **Code**: Licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
- **Research Paper**: Licensed under the Creative Commons Attribution 4.0 International (CC BY 4.0). See the [LICENSE-PAPER](LICENSE-PAPER) file for details.


