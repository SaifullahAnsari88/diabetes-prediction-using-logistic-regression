import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
st.set_page_config(page_title="Diabetes Prediction",page_icon="🩺")
FEATURES=["Pregnancies","Glucose","BloodPressure","BMI","Age"]
@st.cache_resource
def get_model():
    rng=np.random.default_rng(42); n=800; df=pd.DataFrame({"Pregnancies":rng.integers(0,12,n),"Glucose":rng.normal(120,28,n).clip(50,250),"BloodPressure":rng.normal(72,12,n).clip(35,130),"BMI":rng.normal(31,7,n).clip(15,60),"Age":rng.integers(18,80,n)}); df["Diabetes"]=(df.Glucose*.045+df.BMI*.14+df.Age*.025+rng.normal(0,2,n)>9).astype(int); xt,xv,yt,yv=train_test_split(df[FEATURES],df.Diabetes,test_size=.2,random_state=42); m=LogisticRegression(max_iter=1000).fit(xt,yt); return m,accuracy_score(yv,m.predict(xv))
st.title("🩺 Diabetes Prediction"); st.warning("Demo mode: `diabetes.csv` is empty. This is not medical advice and uses synthetic data."); m,score=get_model(); st.metric("Demo validation accuracy",f"{score:.1%}")
with st.form("diabetes"):
    data={"Pregnancies":st.number_input("Pregnancies",0,20,1),"Glucose":st.number_input("Glucose",0.0,300.0,120.0),"BloodPressure":st.number_input("Blood pressure",0.0,200.0,72.0),"BMI":st.number_input("BMI",10.0,80.0,28.0),"Age":st.number_input("Age",1,120,35)}; submit=st.form_submit_button("Assess risk")
if submit: st.error("Higher predicted diabetes risk — consult a qualified clinician.") if m.predict(pd.DataFrame([data]))[0] else st.success("Lower predicted diabetes risk — not a diagnosis.")
