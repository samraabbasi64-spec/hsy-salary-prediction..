import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Page Setting
st.set_page_config(page_title="Petty Cash Prediction", page_icon="💰")
st.title("💰 Petty Cash Prediction App")
st.write("Using Machine Learning - KNN Model")

# 1. DATASET
st.header("1. Dataset")
data = {
    'Category': ['Tea','Tea','Tea','Tea','Tea','Tea','Tea','Tea',
                 'Petrol','Petrol','Petrol','Petrol','Petrol','Petrol','Petrol','Petrol',
                 'Stationery','Stationery','Stationery','Stationery','Stationery','Stationery','Stationery','Stationery'],
    'Amount': [500, 600, 450, 550, 400, 650, 480, 520,
               2000, 2500, 1800, 2200, 3000, 1900, 2600, 2100,
               1000, 1200, 800, 1500, 900, 1700, 1100, 1400],
    'Expense_Type': ['Low','Low','Low','Low','Low','Low','Low','Low',
                     'High','High','High','High','High','High','High','High',
                     'Low','High','Low','High','Low','High','Low','High']
}
df = pd.DataFrame(data)
st.dataframe(df)

# Convert Category to Numbers - KNN needs numbers
mapping = {'Tea': 0, 'Petrol': 1, 'Stationery': 2}
df['Category_num'] = df['Category'].map(mapping)

X = df[['Category_num', 'Amount']]
y = df['Expense_Type']

# 2. TRAIN TEST SPLIT - 80% Train, 20% Test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. KNN MODEL - KNN IS APPLIED HERE
st.header("2. KNN Model Training")
k = st.slider("Select K Value", 1, 5, 3)
st.write(f"You selected K = {k}. It means model will check {k} nearest neighbours.")

model = KNeighborsClassifier(n_neighbors=k)
model.fit(X_train, y_train)
st.success("KNN Model Trained Successfully!")

# 4. MODEL EVALUATION
st.header("3. Model Evaluation")
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred) * 100

st.success(f"Model Accuracy: {acc:.2f}%")
st.write("Confusion Matrix:")
st.write(confusion_matrix(y_test, y_pred))
st.write("Classification Report:")
st.text(classification_report(y_test, y_pred))

# 5. PREDICTION
st.header("4. Make Prediction")
category = st.selectbox("Select Category", ['Tea', 'Petrol', 'Stationery'])
amount = st.number_input("Enter Amount (PKR)", min_value=100, max_value=10000, value=1000)

if st.button("Predict"):
    cat_num = mapping[category]
    result = model.predict([[cat_num, amount]])
    if result[0] == 'High':
        st.error(f"⚠️ Prediction: HIGH Expense - {amount} PKR is high expense!")
    else:
        st.success(f"✅ Prediction: LOW Expense - {amount} PKR is normal expense!")

st.write("---")
st.write("Made by: [Your Name] | Model: KNN | Tool: Python + Streamlit + GitHub")
