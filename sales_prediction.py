import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import os

def run_sales_prediction():
    print("="*60)
    print("          TASK 4: SALES PREDICTION USING PYTHON           ")
    print("="*60)
    
    # 1. Load Dataset
    csv_path = 'Advertising.csv'
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        return

    data = pd.read_csv(csv_path)
    
    # Drop index column if present
    if 'Unnamed: 0' in data.columns:
        data = data.drop(columns=['Unnamed: 0'])
        
    print("\n[1] DATASET HEAD:")
    print(data.head())

    print("\n[2] DATASET INFO:")
    print(data.info())

    print("\n[3] DESCRIPTIVE STATISTICS:")
    print(data.describe())

    # 2. Correlation Matrix
    corr = data.corr()
    print("\n[4] CORRELATION MATRIX:")
    print(corr)

    # Plot Correlation Heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".3f", linewidths=1)
    plt.title('Advertising Channels & Sales Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    heatmap_path = 'correlation_heatmap.png'
    plt.savefig(heatmap_path, dpi=300)
    plt.close()
    print(f"\nSaved correlation heatmap to '{heatmap_path}'")

    # 3. Model Training
    X = data[['TV', 'Radio', 'Newspaper']]
    y = data['Sales']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)

    # 4. Model Evaluation
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)

    print("\n[5] MODEL EVALUATION METRICS:")
    print(f"  - R² Score: {r2:.4f} ({r2*100:.2f}% variance explained)")
    print(f"  - Mean Absolute Error (MAE): {mae:.4f}")
    print(f"  - Mean Squared Error (MSE): {mse:.4f}")
    print(f"  - Root Mean Squared Error (RMSE): {rmse:.4f}")

    # Coefficients
    coef_df = pd.DataFrame({
        'Feature': X.columns,
        'Coefficient': model.coef_
    })
    print("\n[6] FEATURE COEFFICIENTS:")
    print(coef_df.to_string(index=False))
    print(f"Intercept: {model.intercept_:.4f}")

    # Plot Actual vs Predicted
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, color='blue', alpha=0.7, edgecolors='k')
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2, label='Perfect Prediction Line')
    plt.xlabel('Actual Sales (Units)', fontsize=12)
    plt.ylabel('Predicted Sales (Units)', fontsize=12)
    plt.title('Actual vs Predicted Sales (Linear Regression)', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    actual_vs_pred_path = 'actual_vs_predicted.png'
    plt.savefig(actual_vs_pred_path, dpi=300)
    plt.close()
    print(f"Saved actual vs predicted plot to '{actual_vs_pred_path}'")

    # Plot Feature Impact
    plt.figure(figsize=(8, 5))
    sns.barplot(x='Feature', y='Coefficient', data=coef_df, palette='viridis')
    plt.title('Impact of Advertising Budget on Sales (Coefficients)', fontsize=14, fontweight='bold')
    plt.ylabel('Coefficient Value', fontsize=12)
    plt.tight_layout()
    feature_impact_path = 'feature_impact.png'
    plt.savefig(feature_impact_path, dpi=300)
    plt.close()
    print(f"Saved feature impact plot to '{feature_impact_path}'")

    # 5. Future Sales Prediction Example
    sample_plan = pd.DataFrame({
        'TV': [200.0],
        'Radio': [25.0],
        'Newspaper': [20.0]
    })
    predicted_sales = model.predict(sample_plan)[0]
    print("\n[7] SAMPLE FUTURE PREDICTION:")
    print(f"  Ad Budget: TV=${sample_plan['TV'][0]}, Radio=${sample_plan['Radio'][0]}, Newspaper=${sample_plan['Newspaper'][0]}")
    print(f"  Predicted Sales: {predicted_sales:.2f} units")
    print("="*60)

if __name__ == "__main__":
    run_sales_prediction()
