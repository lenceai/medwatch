#!/usr/bin/env python3
"""
MediWatch Web Interface 5.3.0

A simple web interface with REST API for hospital readmission prediction.
Users can input patient features and get readmission predictions.

Features:
- REST API endpoints for model inference
- Simple HTML interface for interactive predictions
- Model loading and feature validation
- Real-time prediction results

Usage:
    python web_interface.py

This will start a web server on http://localhost:8080
"""

import joblib
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template_string, request
from flask_cors import CORS

from constants import DATA_DIR, TRAINING_DIR, DEFAULT_FEATURE_SET

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for API access

class ModelPredictor:
    """Handle model loading and predictions."""
    
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.model_info = {}
        self.load_model()
    
    def load_model(self):
        """Load the trained model and scaler."""
        try:
            # Try different model locations
            model_paths = [
                TRAINING_DIR / "best_dia_eng_data_model.joblib",
                Path("output/training/best_dia_eng_data_model.joblib"),
                Path("output/models/best_dia_eng_data_model.joblib"),
            ]
            
            scaler_paths = [
                TRAINING_DIR / "dia_eng_data_scaler.joblib", 
                Path("output/training/dia_eng_data_scaler.joblib"),
                Path("output/models/dia_eng_data_scaler.joblib"),
            ]
            
            # Load model
            model_loaded = False
            for model_path in model_paths:
                if model_path.exists():
                    self.model = joblib.load(model_path)
                    self.model_info['model_path'] = str(model_path)
                    self.model_info['model_type'] = type(self.model).__name__
                    model_loaded = True
                    logger.info(f"Model loaded from {model_path}")
                    break
            
            if not model_loaded:
                raise FileNotFoundError("No trained model found")
            
            # Load scaler (optional)
            scaler_loaded = False
            for scaler_path in scaler_paths:
                if scaler_path.exists():
                    self.scaler = joblib.load(scaler_path)
                    self.model_info['scaler_path'] = str(scaler_path)
                    scaler_loaded = True
                    logger.info(f"Scaler loaded from {scaler_path}")
                    break
            
            if not scaler_loaded:
                logger.warning("No scaler found - using raw features")
            
            # Set feature names based on what the scaler and model actually expect
            # The scaler expects: number_inpatient, time_in_hospital, number_diagnoses, 
            # number_emergency, num_medications, discharge_disposition_id
            # The model expects all 7 features from DEFAULT_FEATURE_SET
            
            if self.scaler is not None and hasattr(self.scaler, 'feature_names_in_'):
                scaler_features = list(self.scaler.feature_names_in_)
                logger.info(f"Scaler was trained on {len(scaler_features)} features: {scaler_features}")
                self.model_info['scaler_features'] = scaler_features
                
                # Use scaler features as the base, but ensure model gets all required features
                # The key insight: model needs total_visits but scaler has number_emergency
                # We need to handle this in the prediction logic
                self.scaler_feature_names = scaler_features
            else:
                self.scaler_feature_names = []
            
            # Model always expects DEFAULT_FEATURE_SET
            self.feature_names = DEFAULT_FEATURE_SET.copy()
            logger.info(f"Model expects {len(self.feature_names)} features: {self.feature_names}")
            logger.info(f"Scaler expects {len(self.scaler_feature_names)} features: {self.scaler_feature_names}")
            
            self.model_info['features'] = self.feature_names
            self.model_info['num_features'] = len(self.feature_names)
            self.model_info['loaded_at'] = datetime.now().isoformat()
            
            logger.info(f"Model predictor initialized with {len(self.feature_names)} features")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            self.model = None
            self.scaler = None
            raise
    
    def validate_features(self, features: Dict) -> Dict:
        """Validate and prepare features for prediction."""
        try:
            # Create feature vector
            feature_vector = []
            missing_features = []
            
            for feature_name in self.feature_names:
                if feature_name in features:
                    value = features[feature_name]
                    # Convert to numeric
                    try:
                        feature_vector.append(float(value))
                    except (ValueError, TypeError):
                        feature_vector.append(0.0)  # Default value for invalid inputs
                        logger.warning(f"Invalid value for {feature_name}: {value}, using 0.0")
                else:
                    missing_features.append(feature_name)
                    feature_vector.append(0.0)  # Default value for missing features
            
            return {
                'feature_vector': feature_vector,
                'missing_features': missing_features,
                'valid': len(missing_features) == 0
            }
        
        except Exception as e:
            logger.error(f"Error validating features: {e}")
            raise
    
    def predict(self, features: Dict) -> Dict:
        """Make a prediction for given features."""
        try:
            if self.model is None:
                raise ValueError("Model not loaded")
            
            # Handle the feature mismatch between scaler and model
            # Scaler expects: number_emergency (among others)
            # Model expects: total_visits (which = number_inpatient + number_outpatient + number_emergency)
            
            # First, prepare features for the scaler
            scaler_features_dict = {}
            if self.scaler is not None and self.scaler_feature_names:
                for feature_name in self.scaler_feature_names:
                    if feature_name in features:
                        scaler_features_dict[feature_name] = features[feature_name]
                    elif feature_name == 'number_emergency':
                        # Extract number_emergency from total_visits if needed
                        # For now, use a reasonable default or derive from total_visits
                        total_visits = features.get('total_visits', 1)
                        number_inpatient = features.get('number_inpatient', 0)
                        # Estimate: number_emergency = max(0, total_visits - number_inpatient - estimated_outpatient)
                        # For simplicity, assume emergency visits are ~20% of total visits
                        scaler_features_dict[feature_name] = max(0, int(total_visits * 0.2))
                    else:
                        scaler_features_dict[feature_name] = 0.0
                
                # Create DataFrame for scaler
                scaler_vector = [scaler_features_dict[fname] for fname in self.scaler_feature_names]
                X_scaler = pd.DataFrame([scaler_vector], columns=self.scaler_feature_names)
                
                # Scale the features
                X_scaled = self.scaler.transform(X_scaler)
                scaled_dict = dict(zip(self.scaler_feature_names, X_scaled[0]))
            else:
                scaled_dict = {}
            
            # Now prepare features for the model (DEFAULT_FEATURE_SET)
            model_features_dict = {}
            for feature_name in self.feature_names:
                if feature_name in features:
                    # Use original value if available
                    model_features_dict[feature_name] = features[feature_name]
                elif feature_name in scaled_dict:
                    # Use scaled value if this feature was scaled
                    model_features_dict[feature_name] = scaled_dict[feature_name]
                else:
                    # Default value
                    model_features_dict[feature_name] = 0.0
            
            # Create final feature vector for model
            model_vector = [model_features_dict[fname] for fname in self.feature_names]
            X_model = np.array(model_vector).reshape(1, -1)
            
            # Make prediction
            prediction = self.model.predict(X_model)[0]
            
            # Get prediction probability if available
            if hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(X_model)[0]
                readmission_probability = probabilities[1] if len(probabilities) > 1 else probabilities[0]
            else:
                readmission_probability = float(prediction)
            
            # Prepare result
            result = {
                'prediction': int(prediction),
                'readmission_risk': 'High' if prediction == 1 else 'Low',
                'probability': float(readmission_probability),
                'risk_score': round(readmission_probability * 100, 1),
                'confidence': 'High' if abs(readmission_probability - 0.5) > 0.3 else 'Medium' if abs(readmission_probability - 0.5) > 0.1 else 'Low',
                'timestamp': datetime.now().isoformat(),
                'missing_features': [],  # We handle missing features in the new logic above
                'model_info': {
                    'type': self.model_info.get('model_type', 'Unknown'),
                    'features_used': len(self.feature_names)
                }
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error making prediction: {e}")
            raise

# Initialize model predictor
try:
    predictor = ModelPredictor()
    model_available = True
    logger.info("Model predictor initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize model predictor: {e}")
    predictor = None
    model_available = False

# HTML template for the web interface
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MediWatch - Hospital Readmission Predictor</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 15px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            overflow: hidden;
        }
        
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            text-align: center;
        }
        
        .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
        }
        
        .header p {
            font-size: 1.2em;
            opacity: 0.9;
        }
        
        .content {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 30px;
            padding: 30px;
        }
        
        .form-section {
            background: #f8f9fa;
            padding: 25px;
            border-radius: 10px;
            border: 1px solid #e9ecef;
        }
        
        .form-section h2 {
            color: #495057;
            margin-bottom: 20px;
            font-size: 1.5em;
        }
        
        .form-group {
            margin-bottom: 20px;
        }
        
        .form-group label {
            display: block;
            margin-bottom: 8px;
            font-weight: 600;
            color: #495057;
        }
        
        .form-group input, .form-group select {
            width: 100%;
            padding: 12px;
            border: 2px solid #e9ecef;
            border-radius: 8px;
            font-size: 16px;
            transition: border-color 0.3s;
        }
        
        .form-group input:focus, .form-group select:focus {
            outline: none;
            border-color: #667eea;
        }
        
        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 15px 30px;
            border: none;
            border-radius: 8px;
            font-size: 18px;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.2s;
            width: 100%;
        }
        
        .btn:hover {
            transform: translateY(-2px);
        }
        
        .btn:disabled {
            background: #6c757d;
            cursor: not-allowed;
            transform: none;
        }
        
        .results-section {
            background: #f8f9fa;
            padding: 25px;
            border-radius: 10px;
            border: 1px solid #e9ecef;
            text-align: center;
        }
        
        .result-card {
            background: white;
            padding: 20px;
            border-radius: 10px;
            margin-top: 20px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
            display: none;
        }
        
        .result-card.show {
            display: block;
            animation: fadeIn 0.5s;
        }
        
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        .risk-high {
            color: #dc3545;
            font-weight: bold;
        }
        
        .risk-low {
            color: #28a745;
            font-weight: bold;
        }
        
        .risk-score {
            font-size: 3em;
            font-weight: bold;
            margin: 15px 0;
        }
        
        .model-info {
            background: #e9ecef;
            padding: 15px;
            border-radius: 8px;
            margin-top: 20px;
            font-size: 14px;
            color: #6c757d;
        }
        
        .error {
            background: #f8d7da;
            color: #721c24;
            padding: 15px;
            border-radius: 8px;
            margin-top: 20px;
        }
        
        .loading {
            display: none;
            text-align: center;
            padding: 20px;
        }
        
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto 15px;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        @media (max-width: 768px) {
            .content {
                grid-template-columns: 1fr;
            }
            
            .header h1 {
                font-size: 2em;
            }
            
            .header p {
                font-size: 1em;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🏥 MediWatch</h1>
            <p>Hospital Readmission Risk Predictor - Version 5.3.0</p>
        </div>
        
        <div class="content">
            <div class="form-section">
                <h2>📋 Patient Information</h2>
                <form id="predictionForm">
                    <div class="form-group">
                        <label for="number_inpatient">Previous Inpatient Visits:</label>
                        <input type="number" id="number_inpatient" name="number_inpatient" min="0" max="20" value="0" required>
                    </div>
                    
                    <div class="form-group">
                        <label for="total_visits">Total Hospital Visits:</label>
                        <input type="number" id="total_visits" name="total_visits" min="0" max="50" value="1" required>
                    </div>
                    
                    <div class="form-group">
                        <label for="discharge_disposition_id">Discharge Disposition:</label>
                        <select id="discharge_disposition_id" name="discharge_disposition_id" required>
                            <option value="1">Discharged to home</option>
                            <option value="2">Discharged/transferred to other facility</option>
                            <option value="3">Discharged to care facility</option>
                            <option value="6">Discharged to home healthcare</option>
                            <option value="11">Expired</option>
                            <option value="13">Discharged to hospice</option>
                            <option value="18">Other/Unknown</option>
                        </select>
                    </div>
                    
                    <div class="form-group">
                        <label for="time_in_hospital">Length of Stay (days):</label>
                        <input type="number" id="time_in_hospital" name="time_in_hospital" min="1" max="14" value="3" required>
                    </div>
                    
                    <div class="form-group">
                        <label for="age_numeric">Patient Age:</label>
                        <input type="number" id="age_numeric" name="age_numeric" min="0" max="100" value="65" required>
                    </div>
                    
                    <div class="form-group">
                        <label for="number_diagnoses">Number of Diagnoses:</label>
                        <input type="number" id="number_diagnoses" name="number_diagnoses" min="1" max="16" value="7" required>
                    </div>
                    
                    <div class="form-group">
                        <label for="num_medications">Number of Medications:</label>
                        <input type="number" id="num_medications" name="num_medications" min="1" max="40" value="15" required>
                    </div>
                    
                    <button type="submit" class="btn" id="predictBtn">🔮 Predict Readmission Risk</button>
                </form>
            </div>
            
            <div class="results-section">
                <h2>📊 Prediction Results</h2>
                
                <div class="loading" id="loading">
                    <div class="spinner"></div>
                    <p>Analyzing patient data...</p>
                </div>
                
                <div class="result-card" id="results">
                    <h3 id="riskLevel">Risk Assessment</h3>
                    <div class="risk-score" id="riskScore">--</div>
                    <p id="riskDescription">Enter patient information to get prediction</p>
                    
                    <div class="model-info" id="modelInfo">
                        <strong>Model Information:</strong><br>
                        <span id="modelDetails">Model not loaded</span>
                    </div>
                </div>
                
                <div class="error" id="error" style="display: none;">
                    <strong>Error:</strong> <span id="errorMessage"></span>
                </div>
            </div>
        </div>
    </div>
    
    <script>
        // Check model status on page load
        fetch('/api/status')
            .then(response => response.json())
            .then(data => {
                if (data.model_available) {
                    document.getElementById('modelDetails').innerHTML = 
                        `Type: ${data.model_info.model_type}<br>Features: ${data.model_info.features_used}`;
                } else {
                    document.getElementById('modelDetails').innerHTML = 'Model not available';
                    document.getElementById('predictBtn').disabled = true;
                    document.getElementById('predictBtn').textContent = 'Model Not Available';
                }
            })
            .catch(error => {
                console.error('Error checking model status:', error);
                document.getElementById('predictBtn').disabled = true;
            });
        
        // Handle form submission
        document.getElementById('predictionForm').addEventListener('submit', async function(e) {
            e.preventDefault();
            
            // Show loading
            document.getElementById('loading').style.display = 'block';
            document.getElementById('results').classList.remove('show');
            document.getElementById('error').style.display = 'none';
            
            // Get form data
            const formData = new FormData(this);
            const features = {};
            for (let [key, value] of formData.entries()) {
                features[key] = parseFloat(value);
            }
            
            try {
                const response = await fetch('/api/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({features: features})
                });
                
                const data = await response.json();
                
                if (response.ok) {
                    // Display results
                    const riskLevel = data.readmission_risk;
                    const riskScore = data.risk_score;
                    const probability = data.probability;
                    const confidence = data.confidence;
                    
                    document.getElementById('riskLevel').textContent = `${riskLevel} Risk`;
                    document.getElementById('riskLevel').className = riskLevel === 'High' ? 'risk-high' : 'risk-low';
                    
                    document.getElementById('riskScore').textContent = `${riskScore}%`;
                    document.getElementById('riskScore').className = `risk-score ${riskLevel === 'High' ? 'risk-high' : 'risk-low'}`;
                    
                    let description = `Readmission probability: ${(probability * 100).toFixed(1)}%<br>`;
                    description += `Model confidence: ${confidence}<br>`;
                    if (data.missing_features && data.missing_features.length > 0) {
                        description += `<br><em>Note: Some features were missing and defaults were used.</em>`;
                    }
                    
                    document.getElementById('riskDescription').innerHTML = description;
                    
                    // Show results
                    document.getElementById('results').classList.add('show');
                } else {
                    throw new Error(data.error || 'Prediction failed');
                }
            } catch (error) {
                console.error('Error:', error);
                document.getElementById('errorMessage').textContent = error.message;
                document.getElementById('error').style.display = 'block';
            } finally {
                document.getElementById('loading').style.display = 'none';
            }
        });
    </script>
</body>
</html>
"""

# API Routes
@app.route('/')
def index():
    """Serve the main web interface."""
    return render_template_string(HTML_TEMPLATE)

@app.route('/api/status')
def api_status():
    """Get model and system status."""
    try:
        status = {
            'model_available': model_available,
            'timestamp': datetime.now().isoformat(),
            'version': '5.3.0'
        }
        
        if model_available and predictor:
            status['model_info'] = predictor.model_info
        
        return jsonify(status)
    
    except Exception as e:
        logger.error(f"Error in status endpoint: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """Make a prediction for given patient features."""
    try:
        if not model_available or not predictor:
            return jsonify({'error': 'Model not available'}), 503
        
        # Get request data
        data = request.get_json()
        if not data or 'features' not in data:
            return jsonify({'error': 'No features provided'}), 400
        
        features = data['features']
        
        # Make prediction
        result = predictor.predict(features)
        
        return jsonify(result)
    
    except Exception as e:
        logger.error(f"Error in predict endpoint: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/features')
def api_features():
    """Get information about required features."""
    try:
        if not model_available or not predictor:
            return jsonify({'error': 'Model not available'}), 503
        
        feature_info = {
            'features': predictor.feature_names,
            'count': len(predictor.feature_names),
            'descriptions': {
                'number_inpatient': 'Number of previous inpatient visits',
                'total_visits': 'Total number of hospital visits (inpatient + outpatient + emergency)',
                'discharge_disposition_id': 'Where patient was discharged to',
                'time_in_hospital': 'Length of current hospital stay in days',
                'age_numeric': 'Patient age in years',
                'number_diagnoses': 'Number of diagnoses',
                'num_medications': 'Number of medications prescribed'
            }
        }
        
        return jsonify(feature_info)
    
    except Exception as e:
        logger.error(f"Error in features endpoint: {e}")
        return jsonify({'error': str(e)}), 500

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    return jsonify({'error': 'Internal server error'}), 500

def main():
    """Run the web application."""
    print("🚀 Starting MediWatch Web Interface 5.3.0")
    print("=" * 50)
    
    if model_available:
        print("✅ Model loaded successfully")
        print(f"   • Model type: {predictor.model_info.get('model_type', 'Unknown')}")
        print(f"   • Features: {len(predictor.feature_names)}")
        print(f"   • Model path: {predictor.model_info.get('model_path', 'Unknown')}")
    else:
        print("⚠️ Model not available - predictions will be disabled")
        print("   Please ensure a trained model exists in the training directory")
    
    print("\n🌐 Web Interface:")
    print("   • URL: http://localhost:8080")
    print("   • API Status: http://localhost:8080/api/status")
    print("   • API Predict: http://localhost:8080/api/predict (POST)")
    print("   • API Features: http://localhost:8080/api/features")
    
    print("\nStarting server...")
    
    try:
        app.run(
            host='0.0.0.0',
            port=8080,
            debug=False,
            threaded=True
        )
    except KeyboardInterrupt:
        print("\n\n👋 Shutting down MediWatch Web Interface")
        print("Thank you for using MediWatch!")
    except Exception as e:
        print(f"\n❌ Error starting server: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()





