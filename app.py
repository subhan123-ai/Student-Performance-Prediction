import streamlit as st
import pandas as pd
import pickle
import os
BASE_DIR=os.path.dirname(os.path.abspath(__file__))
CSV_FILE=os.path.join(BASE_DIR,"prediction_history.csv")
st.title("Student Performance Prediction")
if "history" not in st.session_state:
    if os.path.exists(CSV_FILE):
        old_df=pd.read_csv(CSV_FILE)
        st.session_state.history=old_df.to_dict("records")
    else:
        st.session_state.history=[]
st.write("Enter Student Information To Predict") 
model_path=os.path.join(BASE_DIR,"student_model.pk1")
with open(model_path,"rb")as file:
    model=pickle.load(file)
study_hours=st.number_input(
    "Enter Study Hours",
    min_value=0.0,
    max_value=24.0,
    value=5.0
    )
attendence=st.number_input(
    "Enter Attendence",
    min_value=0.0,
    max_value=100.0,
    value=70.0
    )
if st.button("Predict Marks"): 
    new_student=pd.DataFrame({
        "Study_Hours":[study_hours],
        "Attendence":[attendence]
        })
    prediction=model.predict(new_student)
    predicted_marks=round(float(prediction[0]),2)
    st.success(f"Predicted Marks:{predicted_marks}")
    st.session_state.history.append({
        "Study_Hours":study_hours,
        "Attendence":attendence,
        "Predicted Marks":predicted_marks
        })
    history_df=pd.DataFrame(st.session_state.history)
    history_df.to_csv(CSV_FILE,index=False)
    st.success("Prediction Saved in CSV!")
st.header("Prediction History")
if st.session_state.history:
    history_df=pd.DataFrame(st.session_state.history)
    st.dataframe(history_df)
else:
    st.info("No Prediction History Available")
if st.session_state.history:
    history_df=pd.DataFrame(st.session_state.history)
    csv=history_df.to_csv(index=False)
    st.download_button(
        label="Download Prediction History",
        data=csv,
        file_name="prediction_history.csv",
        mime="text/csv")
if st.button("Clear Prediction History"):
    st.session_state.history=[]
    empty_df=pd.DataFrame(
        columns=["Study _Hours","Attendence","Predicted Marks"])
    empty_df.to_csv(CSV_FILE,index=False)
    st.success("Predicted History Cleared!")
    st.rerun()
st.header("Prediction Statistics")
if st.session_state.history:
    st.metric(
        "Total Predictions",
        len(st.session_state.history)
        )
    average=sum(
        item["Predicted Marks"]
        for item in st.session_state.history)/len(st.session_state.history)
    st.metric("Average Predicted Marks",round(average,2))
