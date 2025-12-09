import pandas as pd
import gradio as gr
import joblib
import numpy as np

# "Artifact"
pipeline = joblib.load("pipeline.joblib")


def predict(tremor, rigidity, bradykinesia, postural_instability, sleep_disorders, age, depression, weight, height):

    if age < 60:
        return "There are no data points in the dataset for age less than 60. Prediction might be less accurate for this age."
    
    if age < 0:
        return "Age cannot be negative. Please enter a valid age."

    # Convert Yes/No inputs to 0/1
    tremor = 0 if tremor == "No" else 1
    rigidity = 0 if rigidity == "No" else 1
    bradykinesia = 0 if bradykinesia == "No" else 1
    postural_instability = 0 if postural_instability == "No" else 1
    sleep_disorders = 0 if sleep_disorders == "No" else 1
    depression = 0 if depression == "No" else 1

    # BMI calculation
    if height > 0:
        bmi = weight / (height/100)**2
    else:
        return "Height must be greater than zero."
    
    if weight <= 0:
        return "Weight must be greater than zero."

    sample = {
        "Tremor": tremor,
        "Rigidity": rigidity,
        "Bradykinesia": bradykinesia,
        "PosturalInstability": postural_instability,
        "SleepDisorders": sleep_disorders,
        "Age": age,
        "Depression": depression,
        "BMI": bmi,
    }

    sample_df = pd.DataFrame([sample])
    y_pred_prob = pipeline.predict_proba(sample_df)[0][1]  # Get probability for class 1 (Parkinson's)

    return f"Diagnosis: There is a {y_pred_prob*100:.2f}% chance of having Parkinson's Disease"


with gr.Blocks() as demo:
    gr.Markdown("# Parkinson's Disease Prediction")

    age = gr.Number(value=60, label="Age (The data set does not contain data for ages under 60.)", minimum=0)
    weight = gr.Number(value=70, label="Weight (kg)")
    height = gr.Number(value=170, label="Height (cm)")
    tremor = gr.Radio(["No", "Yes"], label="Presence of tremor", value="No")
    rigidity = gr.Radio(["No", "Yes"], label="Presence of muscle rigidity", value="No")
    bradykinesia = gr.Radio(["No", "Yes"], label="""Presence of bradykinesia (You can easily check it yourself by touching your thumb and index finger together repeatedly. 
    If your movements slow down over time, this may indicate bradykinesia. 
    Alternatively, you can check out this video for a more detailed examination:
    https://www.youtube.com/watch?v=9r_eQmG8u6s&ab_channel=DoctorsHub)""", value="No")
    postural_instability = gr.Radio(["No", "Yes"], label="Presence of postural instability", value="No")
    sleep_disorders = gr.Radio(["No", "Yes"], label="Presence of sleep disorders", value="No")
    depression = gr.Radio(["No", "Yes"], label="Presence of depression", value="No")

    predict_btn = gr.Button("Predict", variant="primary")
    diagnosis = gr.Label(label="Diagnosis")

    inputs = [tremor, rigidity, bradykinesia, postural_instability, sleep_disorders, age, depression, weight, height]
    outputs = [diagnosis]

    predict_btn.click(predict, inputs=inputs, outputs=outputs)


if __name__ == "__main__":
    demo.launch()  # Local machine only
    # demo.launch(server_name="0.0.0.0")  # LAN access to local machine
    # demo.launch(share=True)  # Public access to local machine
