import pandas as pd
import streamlit as st
import pickle
import warnings
import plotly.express as px

warnings.filterwarnings("ignore")

st.set_page_config(layout="wide")
st.title("Hotel Cancellation Prediction")

# ---------------- LOAD MODELS ----------------

imputer = pickle.load(open('imputer.pickle','rb'))
rfc = pickle.load(open('rfc_fis_20.pickle','rb'))
scaler = pickle.load(open('scaler.pickle','rb'))
fis = pickle.load(open('fis_20.pickle','rb'))
dummies = pickle.load(open('dummy_cols_project_3.pickle','rb'))

# ---------------- ENCODING FUNCTION ----------------

def smart_encode_hotels(df):
    hotels_encoded = df.copy()
    cat_cols = hotels_encoded.select_dtypes(include=['object']).columns
    for col in cat_cols:
        n_unique = hotels_encoded[col].nunique()
        if n_unique <= 2:
            hotels_encoded[col] = pd.factorize(hotels_encoded[col])[0]
        elif 2 < n_unique <= 6:
            hotels_encoded = pd.get_dummies(hotels_encoded, columns=[col], drop_first=True)
        else:
            top_6 = hotels_encoded[col].value_counts().nlargest(6).index
            hotels_encoded[col] = hotels_encoded[col].where(hotels_encoded[col].isin(top_6), 'Other')
            hotels_encoded = pd.get_dummies(hotels_encoded, columns=[col], drop_first=True)
    return hotels_encoded

# ---------------- FILE UPLOAD ----------------

uploaded_file = st.sidebar.file_uploader("Upload Hotels CSV",type="csv")

if uploaded_file:
    data = pd.read_csv(uploaded_file)

    # ---------------- CLEANING ----------------
    data_clean = data.drop(['company','arrival_date_year','arrival_date_month','arrival_date_week_number','arrival_date_day_of_month','reservation_status_date'], axis=1, errors='ignore')

    data_encoded = smart_encode_hotels(data_clean)

    data_final = data_encoded.drop(columns=['reservation_status_Check-Out','is_canceled'],errors='ignore')

    data_final = data_final.reindex(columns=dummies, fill_value=0)

    data_imputed = imputer.transform(data_final)
    data_scaled = scaler.transform(data_imputed)

    # ---------------- ALIGN FEATURES (FIS 20) ----------------
    data_scaled_df = pd.DataFrame(data_scaled, columns=dummies)

    data_selected = data_scaled_df[fis]

    # ---------------- PREDICTION ----------------
    # Χρησιμοποιούμε .values για να δώσουμε ακριβώς 20 features χωρίς ονόματα
    predictions = rfc.predict(data_selected.values)

    cancellation_predictions = pd.Series(predictions).map({0: "No", 1: "Yes"})

    # 1. ΑΦΑΙΡΕΣΗ ΧΕΙΡΟΚΙΝΗΤΟΥ INDEX - Αφήνουμε το Streamlit να βάλει δικό του
    results = pd.DataFrame({
        "Cancellation Prediction": cancellation_predictions
    })

    # -------- FILTER --------
    filter_choice = st.sidebar.radio("Show bookings:", ("All", "Yes", "No"))

    if filter_choice != "All":
        results = results[
            results["Cancellation Prediction"] == filter_choice
        ]

    st.subheader("Prediction Results")
    st.write(results)

    # -------- BARPLOT --------
    counts = cancellation_predictions.value_counts().reset_index()
    counts.columns = ['Cancel', 'Count']

    fig = px.bar(
        counts,
        x='Cancel',
        y='Count',
        text='Count',
        color='Cancel',
        title='Cancellation Distribution',
        color_discrete_map={'No': 'green', 'Yes': 'red'}
    )

    st.plotly_chart(fig, use_container_width=True)


    st.divider()
    st.subheader("Key Factors (Feature Importance)")

    # Δημιουργία DataFrame για το Importance
    feat_imp = pd.DataFrame({
        'Feature': fis, 
        'Importance': rfc.feature_importances_
    }).sort_values(by='Importance', ascending=True)

    # 2. ΜΕΓΑΛΩΜΑ ΓΡΑΦΗΜΑΤΟΣ & ΔΙΟΡΘΩΣΗ ΟΝΟΜΑΤΩΝ
    fig_imp = px.bar(
        feat_imp, 
        x='Importance', 
        y='Feature', 
        orientation='h',
        title='Feature Importance Score',
        color='Importance', 
        color_continuous_scale='Reds'
    )

    # Ρυθμίσεις για να μην κόβονται τα ονόματα και να είναι πιο μεγάλο (height=800)
    fig_imp.update_layout(
        height=800, 
        margin=dict(l=200), # Δίνει χώρο αριστερά για να φαίνονται ολόκληρα τα ονόματα
        yaxis={'categoryorder': 'total ascending'}
    )
    
    # ---------------- PERFORMANCE EVALUATION ----------------
    st.divider()
    if 'is_canceled' in data.columns:
        st.subheader("Model Performance Evaluation")
        
        actual_status = data['is_canceled'].map({0: "No", 1: "Yes"})
        
        # Υπολογισμός Metrics
        from sklearn.metrics import f1_score, classification_report
        f1_macro = f1_score(actual_status, cancellation_predictions, average='macro')
        correct = (actual_status == cancellation_predictions).sum()
        
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Bookings", len(data))
        m2.metric("Correct Predictions", correct)
        m3.metric("F1 Macro Score", f"{f1_macro:.2f}")

        # ΔΥΟ ΚΟΛΩΝΕΣ: Αριστερά το Matrix, Δεξιά το Report
        col_eval1, col_eval2 = st.columns([1.2, 1])

        with col_eval1:
            cm_data = pd.crosstab(actual_status, cancellation_predictions, 
                                 colnames=['Predicted'], rownames=['Actual'])
            fig_cm = px.imshow(cm_data, text_auto=True, color_continuous_scale='Greens',
                              title="Confusion Matrix", aspect="auto")
            st.plotly_chart(fig_cm, use_container_width=True, key="eval_cm_final")

        with col_eval2:
            st.write("### Classification Report")
            # Δημιουργία του report σε λεξικό και μετά σε DataFrame
            report_dict = classification_report(actual_status, cancellation_predictions, output_dict=True)
            report_df = pd.DataFrame(report_dict).transpose()
            
            # Εμφάνιση των No, Yes και Accuracy
            st.dataframe(report_df.iloc[:2, :3].style.format("{:.2f}"), use_container_width=True)
            
            st.markdown(f"""
            **Detailed Summary:**
            * **Accuracy:** {report_dict['accuracy']:.2%}
            * **Macro F1:** {report_dict['macro avg']['f1-score']:.2f}
            * **Weighted F1:** {report_dict['weighted avg']['f1-score']:.2f}
            """)
    else:
        st.info("Upload a file with 'is_canceled' for accuracy metrics.")

    # -------- FEATURE IMPORTANCE (FIS 20) --------
    st.divider()
    st.subheader("Key Factors (Feature Importance)")

    feat_imp = pd.DataFrame({
        'Feature': fis, 
        'Importance': rfc.feature_importances_
    }).sort_values(by='Importance', ascending=True)

    fig_imp = px.bar(feat_imp, x='Importance', y='Feature', orientation='h',
                     title='Feature Importance Score',
                     color='Importance', color_continuous_scale='Reds')

    fig_imp.update_layout(height=800, margin=dict(l=200), 
                          yaxis={'categoryorder': 'total ascending'})
    
    st.plotly_chart(fig_imp, use_container_width=True)

    # ---------------- ANALYTICS GRID (2x2) ----------------
   
    st.divider()
    st.subheader("Analytics (Bar Charts)")
    data['pred_status'] = cancellation_predictions

    # Δημιουργία πλέγματος 2x2
    r1c1, r1c2 = st.columns(2)
    r2c1, r2c2 = st.columns(2)

    with r1c1:
        fig_lead = px.histogram(data, x='lead_time', color='pred_status', 
                                title='Lead Time Distribution', barmode='group', 
                                nbins=20, color_discrete_map={"No": "green", "Yes": "red"}, 
                                labels={'pred_status': 'Prediction'})
        st.plotly_chart(fig_lead, use_container_width=True, key="bar_lead")

    with r1c2:
        fig_req = px.histogram(data, x='total_of_special_requests', color='pred_status', 
                                title='Special Requests vs Prediction', barmode='group', 
                                color_discrete_map={"No": "green", "Yes": "red"}, 
                                labels={'pred_status': 'Prediction'})
        st.plotly_chart(fig_req, use_container_width=True, key="bar_requests")

    with r2c1:
        adr_limit = data['adr'].quantile(0.98) 
        data_filtered_adr = data[data['adr'] <= adr_limit] 
        fig_adr = px.histogram(data_filtered_adr, x='adr', color='pred_status', 
                               title='ADR Distribution (Filtered Outliers)', barmode='group', 
                               nbins=20, color_discrete_map={"No": "green", "Yes": "red"}, 
                               labels={'pred_status': 'Prediction'})
        st.plotly_chart(fig_adr, use_container_width=True, key="bar_adr")

    with r2c2:
        dep_feat = 'deposit_type_Non Refund' if 'deposit_type_Non Refund' in data.columns else 'deposit_type' 
        fig_dep = px.histogram(data, x=dep_feat, color='pred_status', 
                                title='Deposit Impact on Prediction', barmode='group', 
                                color_discrete_map={"No": "green", "Yes": "red"}, 
                                labels={'pred_status': 'Prediction'})
        st.plotly_chart(fig_dep, use_container_width=True, key="bar_deposit")