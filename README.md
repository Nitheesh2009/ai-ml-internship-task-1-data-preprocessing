# Task 1 – Data Cleaning & Preprocessing (Titanic Dataset)

Cleaning and preparing the Titanic dataset for machine learning using Python, Pandas, NumPy, Matplotlib and Seaborn.
Task 1 of the Elevate Labs AI & ML Internship.

## What I did
1. **Explored the data**: shape, data types, null counts and summary statistics (891 rows, 12 columns).
2. **Handled missing values**
   - `Age` (177 missing): filled with the median
   - `Embarked` (2 missing): filled with the most common value (mode)
   - `Cabin` (687 missing, about 77%): dropped
   - `PassengerId`, `Name`, `Ticket`: dropped (identifiers, not useful for prediction)
3. **Encoded categorical features**
   - `Sex`: label encoding (male = 0, female = 1)
   - `Embarked`: one-hot encoding
4. **Removed outliers**: boxplots before and after, with the IQR rule on `Age` and `Fare` (891 rows reduced to 718)
5. **Standardized** `Age`, `Fare`, `SibSp` and `Parch` with `StandardScaler` (mean 0, standard deviation 1)

## Results
| | Before | After |
|---|---|---|
| Rows | 891 | 718 |
| Columns | 12 | 9 |
| Missing values | 866 | 0 |

Boxplots: `images/boxplots_before.png` and `images/boxplots_after.png`

## Notes
- Outliers are removed before scaling, so extreme values don't distort the mean and standard deviation.
- The IQR rule on `Fare` removes many high-fare passengers (mostly first class). In a real project I would test whether keeping them gives a better model.

## How to run
```bash
pip install -r requirements.txt
python data_preprocessing.py
```
This prints the exploration output, saves the boxplots in `images/` and writes `titanic_cleaned.csv`.

## Files
- `data_preprocessing.py` – full preprocessing script
- `Titanic-Dataset.csv` – original dataset
- `titanic_cleaned.csv` – cleaned output
- `images/` – boxplots before and after outlier removal
- `interview_answers.md` – short answers to the task's interview questions
- `requirements.txt` – libraries used

## Tools
Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn (all free)
