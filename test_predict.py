from app.predict import predict_churn

risky = {"gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
         "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
         "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
         "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
         "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
         "PaymentMethod": "Electronic check", "MonthlyCharges": 85.0, "TotalCharges": 170.0}

loyal = {"gender": "Male", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes",
         "tenure": 60, "PhoneService": "Yes", "MultipleLines": "Yes",
         "InternetService": "DSL", "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
         "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "No",
         "StreamingMovies": "No", "Contract": "Two year", "PaperlessBilling": "No",
         "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 65.0, "TotalCharges": 3900.0}

print(predict_churn(risky))
print(predict_churn(loyal))