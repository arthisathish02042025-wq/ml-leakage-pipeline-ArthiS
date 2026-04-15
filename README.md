# ml-leakage-pipeline-ArthiS

**Task 1 — Reproduce and Identify Leakage**
Train Accuracy: 0.87
Test Accuracy: 0.83
1. Scale the data
Using StandardScaler, calculate the mean and standard deviation of the entire dataset 
 and transform all samples.
2. Split and train
Divide the pre-scaled data into training (

) and testing (

) sets using a random_state of 
, then fit a LogisticRegression model on the training portion.
3. Identify the flaw
The primary issue is data leakage. By scaling the entire dataset before splitting, the mean and variance used for normalization are calculated using information from the test set. This allows the model to indirectly "peek" at the distribution of the unseen test data during the training phase, leading to overly optimistic performance estimates and poor generalization in real-world applications.
Answer
The train accuracy is 
 and the test accuracy is 
. The workflow is flawed because scaling before the split causes information from the test set to leak into the training process.

**Task 2 — Fix the Workflow Using a Pipeline**
Mean Accuracy: 0.8700
Standard Deviation: 0.0179
1. Data Splitting
First, the dataset is split into training and testing sets using train_test_split. This ensures the test data is completely isolated from the training process.
2. Pipeline Creation
A Pipeline is constructed to encapsulate the StandardScaler and LogisticRegression. This setup ensures that during cross-validation, the scaler is fit only on the training folds and then applied to the validation fold, preventing any data leakage.
3. Cross-Validation
The cross_val_score function executes a 5-fold cross-validation on the training set. It calculates the accuracy for each fold, providing a robust estimate of how the model generalizes to unseen data.

**Task 3 — Experiment with Decision Tree Depth**
1. Analyze Depth 1 (Underfitting)
At a depth of 1, the model is too simple (a "stump"). While the gap between train and test accuracy is small, it fails to capture enough complexity in the data to achieve the highest possible performance on either set.
2. Analyze Depth 5 (Best Balance)
A max_depth of 5 provides the best balance. It shows a significant improvement in training accuracy over depth 1 and achieves the highest test accuracy (
), indicating it has learned meaningful patterns that generalize well to unseen data.
3. Analyze Depth 20 (Overfitting)
At a depth of 20, the model achieves perfect training accuracy (
), meaning it has essentially "memorized" the training set, including its noise. Consequently, its test performance drops back down to 
, a classic sign of overfitting.
Final Answer
A max_depth of 5 is the optimal choice because it yields the highest test accuracy, effectively balancing the model's ability to learn from training data without losing generalization power.

