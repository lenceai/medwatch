# MediWatch Web Interface 5.3.0

A beautiful, interactive web interface for hospital readmission prediction using the MediWatch machine learning model.

## 🌟 Features

- **Interactive Web Interface**: Clean, responsive design for easy patient data entry
- **REST API**: Programmatic access for integration with other systems
- **Real-time Predictions**: Instant readmission risk assessment
- **Model Information**: Displays model type, confidence, and feature usage
- **Error Handling**: Robust error handling and validation
- **Mobile Friendly**: Responsive design works on all devices

## 🚀 Quick Start

### Prerequisites
- Python 3.6+
- Trained MediWatch model (run training pipeline first)
- Required dependencies: `flask`, `flask-cors`, `joblib`, `pandas`, `numpy`

### Installation
```bash
# Install dependencies
pip install flask flask-cors joblib pandas numpy

# Ensure you have a trained model
python training_pipeline.py  # if not already done
```

### Running the Interface
```bash
# Start the web server
python web_interface.py

# Or run in the background
nohup python web_interface.py &
```

The interface will be available at: **http://localhost:8080**

## 🖥️ Web Interface

### Patient Input Form
Enter patient information in the form:
- **Previous Inpatient Visits**: Number of previous hospital admissions
- **Total Hospital Visits**: Total visits (inpatient + outpatient + emergency)
- **Discharge Disposition**: Where the patient was discharged to
- **Length of Stay**: Days spent in current hospital stay
- **Patient Age**: Age in years
- **Number of Diagnoses**: Total number of diagnoses
- **Number of Medications**: Total medications prescribed

### Prediction Results
The interface provides:
- **Risk Level**: High or Low readmission risk
- **Risk Score**: Percentage probability (0-100%)
- **Model Confidence**: High, Medium, or Low confidence in prediction
- **Model Information**: Type of model used and number of features

## 🔧 API Endpoints

### Status Check
```bash
GET /api/status
```
Returns model availability and system information.

**Response:**
```json
{
  "model_available": true,
  "timestamp": "2024-01-20T10:30:00",
  "version": "5.3.0",
  "model_info": {
    "model_type": "RandomForestClassifier",
    "features_used": 7
  }
}
```

### Make Prediction
```bash
POST /api/predict
Content-Type: application/json

{
  "features": {
    "number_inpatient": 1,
    "total_visits": 3,
    "discharge_disposition_id": 1,
    "time_in_hospital": 4,
    "age_numeric": 65,
    "number_diagnoses": 8,
    "num_medications": 12
  }
}
```

**Response:**
```json
{
  "prediction": 0,
  "readmission_risk": "Low",
  "probability": 0.25,
  "risk_score": 25.0,
  "confidence": "High",
  "timestamp": "2024-01-20T10:30:00",
  "missing_features": [],
  "model_info": {
    "type": "RandomForestClassifier",
    "features_used": 7
  }
}
```

### Get Feature Information
```bash
GET /api/features
```
Returns information about required features and their descriptions.

## 📱 Usage Examples

### Web Interface
1. Open http://localhost:8080 in your browser
2. Fill in the patient information form
3. Click "Predict Readmission Risk"
4. View the results and risk assessment

### API Usage (Python)
```python
import requests

# Check status
response = requests.get('http://localhost:8080/api/status')
print(response.json())

# Make prediction
patient_data = {
    "features": {
        "number_inpatient": 2,
        "total_visits": 5,
        "discharge_disposition_id": 1,
        "time_in_hospital": 3,
        "age_numeric": 72,
        "number_diagnoses": 9,
        "num_medications": 15
    }
}

response = requests.post('http://localhost:8080/api/predict', json=patient_data)
result = response.json()
print(f"Risk Level: {result['readmission_risk']}")
print(f"Risk Score: {result['risk_score']}%")
```

### API Usage (curl)
```bash
# Check status
curl http://localhost:8080/api/status

# Make prediction
curl -X POST http://localhost:8080/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "number_inpatient": 1,
      "total_visits": 2,
      "discharge_disposition_id": 1,
      "time_in_hospital": 5,
      "age_numeric": 68,
      "number_diagnoses": 7,
      "num_medications": 10
    }
  }'
```

## 🔒 Security Notes

- The interface runs on localhost by default for security
- No authentication is implemented (suitable for internal use)
- Input validation is performed on both client and server side
- For production use, consider adding HTTPS and authentication

## 🐛 Troubleshooting

### Model Not Available
If you see "Model Not Available":
1. Ensure you've run the training pipeline: `python training_pipeline.py`
2. Check that model files exist in `output/training/` or `output/models/`
3. Verify file permissions

### Server Won't Start
- Check if port 8080 is already in use: `lsof -i :8080`
- Try a different port by modifying the `app.run()` call
- Ensure all dependencies are installed

### Prediction Errors
- Verify all required features are provided
- Check that feature values are numeric
- Review server logs for detailed error messages

## 🔧 Customization

### Changing the Port
Edit `web_interface.py` and modify the port in `app.run()`:
```python
app.run(host='0.0.0.0', port=8081)  # Change to desired port
```

### Adding Features
To add new features:
1. Update the `DEFAULT_FEATURE_SET` in `constants.py`
2. Modify the HTML form in the template
3. Update the feature descriptions in the API

### Styling
The interface uses embedded CSS. Modify the `<style>` section in `HTML_TEMPLATE` to customize appearance.

## 📊 Integration with MediWatch Pipeline

The web interface seamlessly integrates with the MediWatch pipeline:
- Automatically loads trained models from the training pipeline
- Uses the same feature set and preprocessing
- Compatible with all MediWatch model types (Random Forest, Logistic Regression, etc.)
- Provides the same prediction format as the inference pipeline

## 🎯 Next Steps

1. **Explore the Walkthrough**: Run `jupyter notebook pipeline_walkthrough.ipynb` for a complete tutorial
2. **Production Deployment**: Deploy to a web server with proper security
3. **Authentication**: Add user authentication for multi-user environments
4. **Database Integration**: Store predictions and patient data
5. **Monitoring**: Add logging and monitoring for production use
6. **Batch Predictions**: Add support for bulk patient predictions

---

**MediWatch 5.3.0** - Hospital Readmission Prediction Made Simple 🏥🤖
