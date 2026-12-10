# Interview Questions – Short Answers

**1. What are the different types of missing data?**
- **MCAR** (Missing Completely At Random): the missing values have no pattern at all.
- **MAR** (Missing At Random): missingness depends on other columns you have (for example, younger people skip an income question).
- **MNAR** (Missing Not At Random): missingness depends on the missing value itself (for example, high earners hide their income).

**2. How do you handle categorical variables?**
Convert them to numbers: label encoding for two values or ordered values, one-hot encoding for unordered values. Rare categories can be grouped together.

**3. Normalization vs standardization?**
Normalization (min-max) squeezes values into 0 to 1. Standardization shifts them to mean 0 and standard deviation 1. Standardization handles outliers better and suits many models (SVM, logistic regression). Normalization suits algorithms that need a fixed range (neural networks, KNN).

**4. How do you detect outliers?**
Boxplots, the IQR rule (below Q1 − 1.5×IQR or above Q3 + 1.5×IQR), Z-score (usually beyond ±3), and histograms or scatter plots.

**5. Why is preprocessing important in ML?**
Models can't use text or missing values, and messy or badly scaled data lowers accuracy. Good preprocessing is often worth more than a fancier model ("garbage in, garbage out").

**6. One-hot encoding vs label encoding?**
Label encoding gives each category a number (0, 1, 2), which can imply a false order. One-hot encoding makes a separate 0/1 column per category, with no false order but more columns.

**7. How do you handle data imbalance?**
Oversample the small class (SMOTE), undersample the large class, use class weights, pick better metrics (precision, recall, F1 instead of accuracy), or collect more data.

**8. Can preprocessing affect model accuracy?**
Yes, a lot. Scaling helps distance-based models, good imputation keeps useful rows, and removing real outliers can help or hurt. Fit scalers and imputers on training data only, to avoid data leakage.
