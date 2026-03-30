"""
Project 2: Predict to Invest - MLR Pipeline for Startup Profitability
Course: AI (ML | DL) Foundation Course
Dataset: 50 Startups (R&D Spend, Administration, Marketing Spend, State -> Profit)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')


def main():
    # ============================================================
    # Step 1: Import Libraries (completed above)
    # ============================================================
    print("=" * 60)
    print("  MULTIPLE LINEAR REGRESSION - STARTUP PROFIT PREDICTION")
    print("=" * 60)

    # Setup plot style
    plt.style.use('seaborn-v0_8-whitegrid')

    # ============================================================
    # Step 2: Load & Inspect the Dataset
    # ============================================================
    print("\n[Step 2] Loading Dataset...")
    df = pd.read_csv('50_startups_dataset.csv')

    print("\n--- First 5 Rows ---")
    print(df.head())

    print("\n--- Dataset Info ---")
    print(df.info())

    print("\n--- Statistical Summary ---")
    print(df.describe())

    print(f"\nDataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")

    # ============================================================
    # Step 3: Exploratory Data Analysis (EDA)
    # ============================================================
    print("\n" + "=" * 60)
    print("[Step 3] Exploratory Data Analysis")
    print("=" * 60)

    # Step 3a: Check for missing values
    print("\n--- Missing Values ---")
    print(df.isnull().sum())

    # Step 3b: Correlation Heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.savefig('eda_correlation_heatmap.png', dpi=150)
    plt.close()
    print("\n[Saved] eda_correlation_heatmap.png")

    # Step 3c: Pairplot
    sns.pairplot(df, hue='State', diag_kind='kde')
    plt.suptitle('Pairplot of Features', y=1.02)
    plt.tight_layout()
    plt.savefig('eda_pairplot.png', dpi=150)
    plt.close()
    print("[Saved] eda_pairplot.png")

    # Step 3d: Distribution of Profit
    plt.figure(figsize=(8, 4))
    sns.histplot(df['Profit'], kde=True, bins=15)
    plt.title('Distribution of Startup Profit')
    plt.xlabel('Profit ($)')
    plt.tight_layout()
    plt.savefig('eda_profit_distribution.png', dpi=150)
    plt.close()
    print("[Saved] eda_profit_distribution.png")

    # Step 3e: State distribution
    print("\n--- State Distribution ---")
    print(df['State'].value_counts())

    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x='State')
    plt.title('Number of Startups by State')
    plt.tight_layout()
    plt.savefig('eda_state_distribution.png', dpi=150)
    plt.close()
    print("[Saved] eda_state_distribution.png")

    # ============================================================
    # Step 4: Data Preprocessing
    # ============================================================
    print("\n" + "=" * 60)
    print("[Step 4] Data Preprocessing")
    print("=" * 60)

    # Step 4a: One-Hot Encode the 'State' column
    df_encoded = pd.get_dummies(df, columns=['State'], drop_first=True)
    print("\n--- Encoded DataFrame (first 5 rows) ---")
    print(df_encoded.head())

    # Step 4b: Separate Features (X) and Target (y)
    X = df_encoded.drop('Profit', axis=1)
    y = df_encoded['Profit']
    print(f"\nFeatures shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Feature columns: {list(X.columns)}")

    # ============================================================
    # Step 5: Train/Test Split
    # ============================================================
    print("\n" + "=" * 60)
    print("[Step 5] Train/Test Split")
    print("=" * 60)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set:     {X_test.shape[0]} samples")

    # ============================================================
    # Step 6: Train the Multiple Linear Regression Model
    # ============================================================
    print("\n" + "=" * 60)
    print("[Step 6] Training Model")
    print("=" * 60)

    model = LinearRegression()
    model.fit(X_train, y_train)
    print("\nModel trained successfully!")

    print(f"\nIntercept: {model.intercept_:.2f}")
    print("\nFeature Coefficients:")
    for feature, coef in zip(X.columns, model.coef_):
        print(f"  {feature:25s} -> {coef:>12.2f}")

    # ============================================================
    # Step 7: Make Predictions
    # ============================================================
    print("\n" + "=" * 60)
    print("[Step 7] Making Predictions")
    print("=" * 60)

    y_pred = model.predict(X_test)

    comparison = pd.DataFrame({
        'Actual Profit': y_test.values,
        'Predicted Profit': y_pred,
        'Difference': y_test.values - y_pred
    })
    print("\n--- Prediction Comparison ---")
    print(comparison)

    # ============================================================
    # Step 8: Model Evaluation
    # ============================================================
    print("\n" + "=" * 60)
    print("[Step 8] Model Evaluation")
    print("=" * 60)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)

    print("\n" + "-" * 40)
    print("  MODEL EVALUATION METRICS")
    print("-" * 40)
    print(f"  R2 Score : {r2:.4f}")
    print(f"  MAE      : ${mae:,.2f}")
    print(f"  MSE      : ${mse:,.2f}")
    print(f"  RMSE     : ${rmse:,.2f}")
    print("-" * 40)

    # ============================================================
    # Step 9: Visualize Results
    # ============================================================
    print("\n" + "=" * 60)
    print("[Step 9] Visualizing Results")
    print("=" * 60)

    # Step 9a: Actual vs Predicted Plot
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.7, edgecolors='k', s=80)
    line_range = [y_test.min(), y_test.max()]
    plt.plot(line_range, line_range, 'r--', linewidth=2, label='Perfect Prediction')
    plt.xlabel('Actual Profit ($)')
    plt.ylabel('Predicted Profit ($)')
    plt.title('Actual vs Predicted Startup Profit')
    plt.legend()
    plt.tight_layout()
    plt.savefig('results_actual_vs_predicted.png', dpi=150)
    plt.close()
    print("\n[Saved] results_actual_vs_predicted.png")

    # Step 9b: Residual Distribution
    residuals = y_test - y_pred
    plt.figure(figsize=(8, 4))
    sns.histplot(residuals, kde=True, bins=10)
    plt.axvline(x=0, color='red', linestyle='--')
    plt.title('Distribution of Residuals')
    plt.xlabel('Residual (Actual - Predicted)')
    plt.tight_layout()
    plt.savefig('results_residual_distribution.png', dpi=150)
    plt.close()
    print("[Saved] results_residual_distribution.png")

    # ============================================================
    # Step 10: Feature Importance Analysis
    # ============================================================
    print("\n" + "=" * 60)
    print("[Step 10] Feature Importance Analysis")
    print("=" * 60)

    importance = pd.DataFrame({
        'Feature': X.columns,
        'Coefficient': model.coef_
    }).sort_values('Coefficient', key=abs, ascending=True)

    print("\n--- Feature Importance (sorted by absolute coefficient) ---")
    print(importance.to_string(index=False))

    plt.figure(figsize=(8, 5))
    plt.barh(importance['Feature'], importance['Coefficient'])
    plt.xlabel('Coefficient Value')
    plt.title('Feature Importance (MLR Coefficients)')
    plt.tight_layout()
    plt.savefig('results_feature_importance.png', dpi=150)
    plt.close()
    print("\n[Saved] results_feature_importance.png")

    # ============================================================
    # Step 11: Prediction for New Startup
    # ============================================================
    print("\n" + "=" * 60)
    print("[Step 11] Predicting for New Startup")
    print("=" * 60)

    # Get the state columns dynamically
    state_cols = [col for col in X.columns if col.startswith('State_')]

    # Example: R&D=160000, Admin=130000, Marketing=300000, State=California
    # (State_Pakistan=0, State_Istanbul=0 means California is the reference)
    new_startup_data = {
        'R&D Spend': [160000],
        'Administration': [130000],
        'Marketing Spend': [300000]
    }
    for col in state_cols:
        new_startup_data[col] = [0]

    new_startup = pd.DataFrame(new_startup_data)
    predicted_profit = model.predict(new_startup)
    print(f"\nExample Startup: R&D=$160,000, Admin=$130,000, Marketing=$300,000, State=California")
    print(f"Predicted Profit: ${predicted_profit[0]:,.2f}")

    # Another example: State=Pakistan
    new_startup_data2 = {
        'R&D Spend': [160000],
        'Administration': [130000],
        'Marketing Spend': [300000]
    }
    for col in state_cols:
        if col == 'State_Pakistan':
            new_startup_data2[col] = [1]
        else:
            new_startup_data2[col] = [0]

    new_startup2 = pd.DataFrame(new_startup_data2)
    predicted_profit2 = model.predict(new_startup2)
    print(f"\nExample Startup: R&D=$160,000, Admin=$130,000, Marketing=$300,000, State=Pakistan")
    print(f"Predicted Profit: ${predicted_profit2[0]:,.2f}")

    # ============================================================
    # Step 12: Conclusion & Key Takeaways
    # ============================================================
    print("\n" + "=" * 60)
    print("CONCLUSION & KEY TAKEAWAYS")
    print("=" * 60)

    print(f"""
    1. R² Score: {r2:.4f}
       - This indicates that {r2*100:.2f}% of the variance in startup profit
         can be explained by the model. This is a good score for regression.

    2. Most Important Feature: R&D Spend
       - Coefficient: {importance[importance['Feature']=='R&D Spend']['Coefficient'].values[0]:.2f}
       - Business Insight: R&D spending has the highest impact on profit,
         suggesting startups that invest more in innovation tend to be more profitable.

    3. State Impact:
       - The state coefficients show how location affects profit relative to
         the baseline state (California).

    4. Model Limitations:
       - Small dataset (50 samples) limits generalization
       - Linear relationship assumption may not hold for all features
       - Potential outliers could affect predictions

    5. Next Steps:
       - Collect more data for better generalization
       - Try polynomial features for non-linear relationships
       - Apply regularization (Ridge/Lasso) to prevent overfitting
       - Explore interaction terms between features
    """)

    print("=" * 60)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("All visualizations saved as PNG files.")
    print("=" * 60)


if __name__ == "__main__":
    main()