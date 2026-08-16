import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import os

st.set_page_config(
    page_title="Sales Prediction Dashboard",
    page_icon="📈",
    layout="wide"
)

# Custom CSS for styling
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stMetric {
        background: linear-gradient(135deg, #1e2638 0%, #0d1424 100%);
        padding: 15px;
        border-radius: 12px;
        border: 1px solid #2e384d;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
    .stMetric label {
        color: #8b9bb4 !important;
        font-weight: 600;
    }
    .stMetric [data-testid="stMetricValue"] {
        color: #38ef7d !important;
        font-size: 1.8rem !important;
        font-weight: 700;
    }
    .prediction-card {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 25px;
        border-radius: 16px;
        color: white;
        text-align: center;
        margin-bottom: 25px;
        box-shadow: 0 10px 20px rgba(56, 239, 125, 0.2);
    }
    .prediction-title {
        font-size: 1.2rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 10px;
        opacity: 0.9;
    }
    .prediction-value {
        font-size: 3.2rem;
        font-weight: 800;
        margin: 0;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    csv_path = 'Advertising.csv'
    if not os.path.exists(csv_path):
        st.error(f"Dataset '{csv_path}' not found!")
        return None
    df = pd.read_csv(csv_path)
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
    return df

@st.cache_resource
def train_models(df):
    X = df[['TV', 'Radio', 'Newspaper']]
    y = df['Sales']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42)
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        mse = mean_squared_error(y_test, preds)
        rmse = np.sqrt(mse)
        results[name] = {
            "model": model,
            "r2": r2,
            "mae": mae,
            "mse": mse,
            "rmse": rmse,
            "preds": preds,
            "y_test": y_test,
            "X_test": X_test
        }
    return results, X_train, y_train

def main():
    st.title("📈 Advertising Sales Prediction Dashboard")
    st.markdown("Forecast product sales based on advertising budgets across **TV**, **Radio**, and **Newspaper** channels.")

    df = load_data()
    if df is None:
        return

    models_res, X_train, y_train = train_models(df)

    # Sidebar Navigation & Controls
    st.sidebar.header("⚙️ Model & Input Controls")
    selected_model_name = st.sidebar.selectbox("Select Prediction Model", list(models_res.keys()))
    selected_model_info = models_res[selected_model_name]
    active_model = selected_model_info["model"]

    st.sidebar.subheader("💰 Input Advertising Budget ($)")
    tv_budget = st.sidebar.slider("TV Advertising Budget", min_value=0.0, max_value=400.0, value=200.0, step=1.0)
    radio_budget = st.sidebar.slider("Radio Advertising Budget", min_value=0.0, max_value=100.0, value=25.0, step=0.5)
    newspaper_budget = st.sidebar.slider("Newspaper Advertising Budget", min_value=0.0, max_value=150.0, value=20.0, step=0.5)

    # Prediction Card
    user_input = pd.DataFrame({'TV': [tv_budget], 'Radio': [radio_budget], 'Newspaper': [newspaper_budget]})
    pred_sales = active_model.predict(user_input)[0]

    st.markdown(f"""
        <div class="prediction-card">
            <div class="prediction-title">Predicted Sales Revenue</div>
            <div class="prediction-value">{pred_sales:.2f} <span style="font-size: 1.5rem; font-weight: normal;">Units</span></div>
            <div style="margin-top: 10px; opacity: 0.8; font-size: 0.9rem;">Model: {selected_model_name}</div>
        </div>
    """, unsafe_allow_html=True)

    # Key Performance Metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("R² Score (Accuracy)", f"{selected_model_info['r2']*100:.2f}%")
    col2.metric("Root Mean Sq Error (RMSE)", f"{selected_model_info['rmse']:.3f}")
    col3.metric("Mean Abs Error (MAE)", f"{selected_model_info['mae']:.3f}")
    col4.metric("Dataset Total Records", f"{len(df)}")

    st.divider()

    # Tabs for detailed analysis
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Exploratory Data Analysis", "🎯 Model Evaluation & Plots", "⚖️ Model Comparison", "📄 Dataset Preview"])

    with tab1:
        st.subheader("Advertising Channels vs. Sales Correlations")
        col_a, col_b = st.columns([1, 1])

        with col_a:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.heatmap(df.corr(), annot=True, cmap="mako", fmt=".3f", ax=ax, cbar=True)
            ax.set_title("Correlation Heatmap", fontsize=12, fontweight="bold")
            st.pyplot(fig)

        with col_b:
            st.write("### Channel Impact Insights")
            st.write("""
            - **TV Advertising**: Shows the highest positive correlation (~0.78) with Sales. Primary revenue driver.
            - **Radio Advertising**: Moderate positive correlation (~0.58) with Sales. Significant boost when paired with TV.
            - **Newspaper Advertising**: Weakest correlation (~0.23) with Sales. Minimal direct influence on revenue.
            """)

        st.subheader("Scatter Plots & Regression Trends")
        fig_scatter, axes = plt.subplots(1, 3, figsize=(15, 4))
        channels = ['TV', 'Radio', 'Newspaper']
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

        for i, ch in enumerate(channels):
            sns.regplot(x=ch, y='Sales', data=df, ax=axes[i], color=colors[i], scatter_kws={'alpha':0.6})
            axes[i].set_title(f"{ch} Budget vs Sales", fontweight="bold")
            axes[i].set_xlabel(f"{ch} Spend ($)")
            axes[i].set_ylabel("Sales (Units)")

        plt.tight_layout()
        st.pyplot(fig_scatter)

    with tab2:
        st.subheader(f"Model Performance: {selected_model_name}")
        col_c, col_d = st.columns([1, 1])

        with col_c:
            fig_pred, ax_pred = plt.subplots(figsize=(6, 4.5))
            ax_pred.scatter(selected_model_info['y_test'], selected_model_info['preds'], color='#38ef7d', alpha=0.7, edgecolors='k')
            min_val = min(df['Sales'].min(), selected_model_info['preds'].min())
            max_val = max(df['Sales'].max(), selected_model_info['preds'].max())
            ax_pred.plot([min_val, max_val], [min_val, max_val], 'r--', label='Ideal 1:1 Match Line')
            ax_pred.set_xlabel("Actual Sales")
            ax_pred.set_ylabel("Predicted Sales")
            ax_pred.set_title("Actual vs Predicted Sales", fontweight="bold")
            ax_pred.legend()
            ax_pred.grid(True, linestyle='--', alpha=0.3)
            st.pyplot(fig_pred)

        with col_d:
            if hasattr(active_model, "coef_"):
                st.write("### Linear Model Feature Coefficients")
                coef_data = pd.DataFrame({
                    "Advertising Channel": ['TV', 'Radio', 'Newspaper'],
                    "Coefficient": active_model.coef_
                })
                st.dataframe(coef_data, use_container_width=True)
                fig_coef, ax_coef = plt.subplots(figsize=(6, 3.5))
                sns.barplot(x="Advertising Channel", y="Coefficient", data=coef_data, palette="viridis", ax=ax_coef)
                ax_coef.set_title("Feature Weight / Impact per $ Spent", fontweight="bold")
                st.pyplot(fig_coef)
            elif hasattr(active_model, "feature_importances_"):
                st.write("### Tree Feature Importance")
                imp_data = pd.DataFrame({
                    "Advertising Channel": ['TV', 'Radio', 'Newspaper'],
                    "Importance": active_model.feature_importances_
                })
                st.dataframe(imp_data, use_container_width=True)
                fig_imp, ax_imp = plt.subplots(figsize=(6, 3.5))
                sns.barplot(x="Advertising Channel", y="Importance", data=imp_data, palette="magma", ax=ax_imp)
                ax_imp.set_title("Relative Feature Importance", fontweight="bold")
                st.pyplot(fig_imp)

    with tab3:
        st.subheader("Performance Across Regression Algorithms")
        comp_df = pd.DataFrame([
            {
                "Model": name,
                "R² Score": f"{res['r2']*100:.2f}%",
                "RMSE": f"{res['rmse']:.4f}",
                "MAE": f"{res['mae']:.4f}",
                "MSE": f"{res['mse']:.4f}"
            }
            for name, res in models_res.items()
        ])
        st.table(comp_df)

    with tab4:
        st.subheader("Advertising Dataset Overview")
        st.dataframe(df, use_container_width=True)
        st.write("### Summary Statistics")
        st.dataframe(df.describe().T, use_container_width=True)

if __name__ == "__main__":
    main()
