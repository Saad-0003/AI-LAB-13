# Iris Lab — Flower species predictor

**Air University Islamabad, Kamra Campus · CS-344L Artificial Intelligence Lab · Lab 13 (Open-Ended Lab)**

A local Flask website for a campus botany club exhibit. Visitors measure a flower, submit the four numerical measurements, and receive a predicted iris species without writing Python. It is an educational identifier, not a definitive botanical identification.

## 1. Run in VS Code

Prerequisites: Python 3.12 recommended (3.11–3.13 supported by the pinned packages), VS Code, a web browser, and Git for submission. Install the Python extension in VS Code if preferred. No API keys or external data downloads are required; the Iris data ships with scikit-learn. Installing packages for the first time requires internet access.

1. Extract the ZIP and open the **Lab-13** folder using **File → Open Folder** in VS Code (you should see `app.py` at the top level).
2. Open **Terminal → New Terminal** and use the following Windows commands. The virtual environment is optional but recommended.

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe train_model.py
   .\.venv\Scripts\python.exe app.py
   ```

   If Python 3.12 is installed as `python` rather than `py`, use `python -m venv .venv` for the first command. If using an existing Python environment, use the PDF's commands:

   ```bash
   python -m pip install -r requirements.txt
   python train_model.py
   python app.py
   ```

   macOS/Linux virtual environment equivalent:

   ```bash
   python3 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   .venv/bin/python train_model.py
   .venv/bin/python app.py
   ```

3. Open <http://127.0.0.1:5000/> in your browser. Use the two example buttons to populate the form; click **Predict species**.
4. Stop Flask by pressing **Ctrl+C** in the terminal. Run the training command again if the model file is missing or if you change training code.

Optional: select the virtual environment via **Ctrl+Shift+P → Python: Select Interpreter**. If port 5000 is busy, stop the other server before starting this one. If a browser displays raw HTML, make sure you opened the Flask URL, not the template file or Live Server.

## 2. Problem and data

- **Intended user:** a visitor at a campus botany club exhibit.
- **Question:** given four iris flower measurements, which of the three species best matches the observation?
- **Target:** categorical species: 0 = setosa, 1 = versicolor, 2 = virginica. Names come from `iris.target_names`.
- **Data source:** Fisher's public Iris dataset, distributed with scikit-learn. See [scikit-learn Iris dataset documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html) and [UCI Iris dataset](https://archive.ics.uci.edu/dataset/53/iris), DOI: 10.24432/C56C76.
- **Retrieval:** `from sklearn.datasets import load_iris; iris = load_iris(as_frame=True)`. No account, personal information, identifiers or external CSV are needed.
- **Dataset inspection:** 150 observations; 50 per class; zero missing values in all four inputs and the target. The input DataFrame contains only measurements, with the target stored separately. Row indices are not features.

### Feature selection and accepted ranges

| Input (cm) | Meaning and justification | Training min–max | Accepted range |
|---|---|---:|---:|
| Sepal length | Length of the flower's outer sepal; distinguishes overall size | 4.3–7.9 | 4–8 |
| Sepal width | Width of the outer sepal; adds a shape measurement | 2.0–3.9 | 2–4.5 |
| Petal length | Length of a petal; helps distinguish short-petaled setosa from longer-petaled species | 1.1–6.9 | 1–7 |
| Petal width | Width of a petal; adds discrimination between species with similar lengths | 0.1–2.5 | 0.1–2.5 |

All four are measurable on a new flower before its identity is known. Petal dimensions are especially useful because they describe the flower's morphology without revealing its label. The inclusive input bounds cover the observed training measurements, rounded outward where appropriate to accommodate small measurement differences. They are reasonable exhibit limits, not universal botanical limits. Values outside these limits are rejected and values inside can still be unusual. No test samples or validation scores were used to tune the range or feature choices.

## 3. Fair comparison and model selection

The fixed random seed is **42**. A stratified test split is reserved first (20%); the remaining data is split into training and validation (75/25 of the remaining 120). Both candidates use exactly the same training rows and validation rows. These three sets are disjoint.

| Split | Observations | Setosa | Versicolor | Virginica |
|---|---:|---:|---:|---:|
| Training (60%) | 90 | 30 | 30 | 30 |
| Validation (20%) | 30 | 10 | 10 | 10 |
| Held-out test (20%) | 30 | 10 | 10 | 10 |

KNN uses a scikit-learn pipeline containing StandardScaler and KNeighborsClassifier. The scaler is fitted solely on training rows; validation, test and website inputs are transformed using those same fitted parameters. Decision Tree does not require scaling.

**Metric:** accuracy (correct labels / total observations). The classes are equally represented, so accuracy measures the fraction of correct species classifications in an easily understandable way. For an imbalanced future dataset, macro F1 would be a useful additional metric.

### Actual validation results

| Classifier | Key settings | Validation accuracy | Trade-off |
|---|---|---:|---|
| Decision Tree | max_depth=3; random_state=42; default Gini criterion | 90.00% (27/30) | Simple threshold rules and fast predictions; restricted depth may miss useful boundaries. |
| K-Nearest Neighbors | StandardScaler; k=5; uniform voting; Euclidean distance (default Minkowski p=2) | **93.33% (28/30)** | Similar-flower voting is intuitive and suitable for a small dataset; sensitive to scales and overlapping classes. |

**Selection:** KNN achieved the higher validation score, by one correct observation (3.33 percentage points). Its practical advantage is that a visitor can understand a prediction as the majority species among five similar measured flowers. On only 90 training examples, storing and searching the data is inexpensive. This small difference does not prove that KNN is universally superior. If validation scores tie in a future run, the script favors the simpler tree.

### Independent test result (selected model only)

The exact fitted validation-selected model was evaluated on the reserved test set, without refitting on validation or tuning against the test data.

**Accuracy: 96.67% (29/30).** This is overall held-out accuracy, not the confidence or probability that any individual website prediction is correct.

Confusion matrix (rows = actual; columns = predicted):

| Actual / predicted | Setosa | Versicolor | Virginica |
|---|---:|---:|---:|
| Setosa | 10 | 0 | 0 |
| Versicolor | 0 | 10 | 0 |
| Virginica | 0 | 1 | 9 |

An incorrect prediction occurred at dataset row index 134 (zero-based): 6.1, 2.6, 5.6, 1.4 cm. The known class is virginica but the selected model predicted versicolor. The measurements of these species overlap, so a neighborhood of similar samples can vote for the wrong species. Small measurement errors or a flower outside the three supported species can also lead to wrong results. A visitor should remeasure and consult a field guide or botany expert instead of relying solely on the model.

Training writes `model/model.joblib`, containing the complete fitted pipeline, field metadata, feature order, numeric-to-species mapping, model name and evaluation evidence. It also generates `model/evaluation.json` with counts, missing values, splits, scores and test errors. Both generated files are excluded from version control.

## 4. Website implementation

- `app.py` loads the saved pipeline once at startup (no fitting per request).
- `templates/index.html` provides a labeled form, ranges, example values, prediction details, limitations, and clearly distinguished validation and independent test scores.
- `static/style.css` provides a responsive interface.
- Flask validates missing, non-numeric, non-finite and out-of-range inputs, displays the exact field error and never calls the classifier on invalid input. The use of a text input with decimal keyboard and `novalidate` lets Flask show meaningful server-side error feedback.
- Valid inputs are placed into a pandas DataFrame in the stored feature order, passed into the saved preprocessing/classifier pipeline, then mapped to readable species names. The submitted measurements and model name appear with the result.

## 5. Demonstration and documented checks

All measurements below are in centimeters, in this order: sepal length, sepal width, petal length, petal width. The first two examples are known labeled samples from distinct classes in the held-out set. Each was submitted through the live browser form and compared to a direct call to the saved Python classifier.

| Check | Inputs (in feature order) | Known / expected behavior | Actual website result | Direct Python model | Status |
|---|---|---|---|---|---|
| Valid 1 | 4.4, 3.0, 1.3, 0.2 | Iris setosa (row 38) | Iris setosa | setosa | PASS |
| Valid 2 | 6.1, 3.0, 4.9, 1.8 | Iris virginica (row 127) | Iris virginica | virginica | PASS |
| Invalid 3 | blank, abc, 99, 0.2 | Missing sepal length, non-numeric sepal width, out-of-range petal length; no prediction | All three fields flagged; prediction paused; no class displayed | Not called | PASS |

### Browser screenshots

Captured from the running local Flask application, not mockups.

**Check 1 — Setosa**

![Valid setosa prediction](screenshots/01-setosa.png)

**Check 2 — Virginica**

![Valid virginica prediction](screenshots/02-virginica.png)

**Check 3 — Invalid input**

![Invalid input validation](screenshots/03-invalid.png)

### Reproduce automated checks

After training, run:

```bash
python -m unittest discover -s tests -v
```

If using a virtual environment without activation on Windows, replace `python` with `.\.venv\Scripts\python.exe`. These tests check the initial page, two correct known-class predictions, agreement with direct Python model predictions, and missing/non-numeric/out-of-range/NaN/infinity input. The invalid tests mock the prediction method and verify that it is never called.

Actual training results from the executed script are recorded in `tests/training_results.json`. Actual browser results are also stored in `tests/browser_results.json`.

## 6. Demonstration sequence (what to explain)

1. Show the dataset and count inspection in the training terminal; explain the three stratified splits and the fixed seed.
2. Explain that both models are fitted on training data and compared using validation accuracy; KNN won. The independent test result is 29/30.
3. Open the local website. Select Setosa and Predict; repeat with Virginica.
4. Clear and submit invalid values (blank, abc, 99, 0.2); point out the three field errors and suppressed prediction.
5. Explain the saved pipeline, feature order and label mapping. Discuss the observed virginica/versicolor error and recommended expert confirmation.

## 7. Repository submission

Copy the contents of this folder into the required `5th-Semester/AI-Lab/Lab-13` path **inside your existing coursework repository**. Do not nest another Git repository inside it. The `.gitignore` excludes the virtual environment, model artifacts and Python caches. From the existing repository root:

```bash
git status
git add -- 5th-Semester/AI-Lab/Lab-13
git diff --cached --stat
git commit -m "Complete AI Lab 13 Iris prediction website"
git push
```

Adjust the `git add` path if your repository itself is named 5th-Semester. Check the staged files before committing; generated models and virtual environments must not be included. Submit the pushed repository's link as instructed, and personally demonstrate the local application.

## 8. Required file structure

```text
Lab-13/
├── .gitignore
├── README.md
├── requirements.txt
├── train_model.py
├── app.py
├── templates/
│   └── index.html
├── static/
│   └── style.css
├── screenshots/
│   ├── 01-setosa.png
│   ├── 02-virginica.png
│   └── 03-invalid.png
├── tests/
│   ├── test_app.py
│   ├── browser_results.json
│   └── training_results.json
└── model/                  # generated by training; not committed
    ├── model.joblib
    └── evaluation.json
```

### Rubric coverage

| Assessment | Marks | Evidence |
|---|---:|---|
| User need, dataset, features | 3 | Section 2 and training inspection |
| Fair comparison, choice, independent test | 5 | Section 3; training script |
| Working prediction, validation, labels | 7 | Flask app and form |
| Three checks and limitation | 3 | Section 5, screenshots; observed error in Section 3 |
| Reproducible repository and demo | 2 | Setup, source and requirements; student submission and live explanation |

The technical project covers the assessment requirements; the instructor determines the final marks.
