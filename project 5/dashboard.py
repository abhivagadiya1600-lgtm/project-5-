import streamlit as pd_stream
import pandas as pd
import sqlite3
import os

db_path = "telecom_production.db"

def load_db_data():
    conn = sqlite3.connect(db_path)
    query_df = pd.read_sql("SELECT * FROM user_satisfaction", conn)
    conn.close()
    return query_df

try:
    df = load_db_data()
    
    # 1. Header Section
    pd_stream.title("📱 TellCo Subscriber Analytics Dashboard")
    pd_stream.markdown("### Interactive Executive Web Portal – Investor Due Diligence Framework")
    pd_stream.markdown("---")

    # 2. GLOBAL KPI METRICS
    col1, col2, col3 = pd_stream.columns(3)
    total_subscribers = len(df)
    
    # Updated to match your exact database column spelling: 'Satisfaction_Score'
    if 'Satisfaction_Score' in df.columns:
        avg_satisfaction = round(df['Satisfaction_Score'].mean(), 2)
        satisfaction_display = f"{avg_satisfaction} / 5"
    else:
        satisfaction_display = "Data Pending"
        
    col1.metric(label="Total Subscribers Traced", value=f"{total_subscribers:,}")
    col2.metric(label="Avg Satisfaction Engine", value=satisfaction_display)
    col3.metric(label="Operational Status", value="Active")
    pd_stream.markdown("---")

    # 3. User Lookup Input
    user_input = pd_stream.text_input("Enter a specific User ID to search (Leave empty to view top records):")

    if user_input.strip() == "":
        pd_stream.info("Type a specific User_ID above to parse localized profile architectures.")
        pd_stream.dataframe(df.head(10), width="stretch")
    else:
        # Note: If your column name is different than 'User_ID' (like 'bearer_id'), swap it here
        query = f"SELECT * FROM user_satisfaction WHERE User_ID = '{user_input.strip()}'"
        
        try:
            temp_conn = sqlite3.connect(db_path)
            filtered_df = pd.read_sql(query, temp_conn)
            temp_conn.close()
            
            if not filtered_df.empty:
                pd_stream.success(f"Profile found for User ID: {user_input}")
                pd_stream.dataframe(filtered_df, width="stretch")
            else:
                pd_stream.warning(f"No records found matching User ID: {user_input}. Showing default overview instead.")
                pd_stream.dataframe(df.head(10), width="stretch")
                
        except Exception as sql_err:
            pd_stream.error(f"Error querying user profile: {str(sql_err)}")

    # 4. MACHINE LEARNING MODEL PERFORMANCE
    pd_stream.markdown("---")
    pd_stream.markdown("### 📊 Model Diagnostics & Analytics")
    
    with pd_stream.expander("Click to view Churn Prediction Model Accuracy (Confusion Matrix)"):
        if os.path.exists("ml_confusion_matrix.png"):
            pd_stream.image("ml_confusion_matrix.png", caption="Model Confusion Matrix Validation", width="stretch")
        else:
            pd_stream.warning("Confusion matrix image file ('ml_confusion_matrix.png') not found in root path.")

except Exception as e:
    pd_stream.error(f"Failed to bind dataset: {str(e)}")
    pd_stream.info("Verify your 'telecom_production.db' file sits completely populated in the project directory.")
