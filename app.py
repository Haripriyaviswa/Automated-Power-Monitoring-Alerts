import os
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from functools import wraps
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import datetime

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'

# Database configuration
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///smart_home.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# Define models
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)
    user_type = db.Column(db.String(20), nullable=False)  # 'user' or 'eb_officer'
    threshold = db.Column(db.Float, default=100.0)  # Default threshold for 24h consumption

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.datetime.utcnow)
    hour = db.Column(db.Integer, nullable=False)
    temperature = db.Column(db.Float, nullable=False)
    humidity = db.Column(db.Float, nullable=False)
    appliance_usage = db.Column(db.Float, nullable=False)
    lights = db.Column(db.Float, nullable=False)
    kitchen_load = db.Column(db.Float, nullable=False)
    laundry_load = db.Column(db.Float, nullable=False)
    ac_usage = db.Column(db.Float, nullable=False)
    other_load = db.Column(db.Float, nullable=False)
    total_current = db.Column(db.Float, nullable=False)
    next_1h = db.Column(db.Float, nullable=False)
    next_12h = db.Column(db.Float, nullable=False)
    next_24h = db.Column(db.Float, nullable=False)
    exceeded = db.Column(db.Boolean, default=False)

# Load models and scalers
def load_models():
    global scaler, target_scaler, best_models, linear_model
    
    scaler = joblib.load('models/scaler.pkl')
    target_scaler = joblib.load('models/target_scaler.pkl')
    best_models = joblib.load('models/best_models_info.pkl')
    linear_model = joblib.load('models/linear_regression_model.pkl')

# Initialize models
load_models()

# Login required decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('You need to be logged in to access this page.', 'danger')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# EB officer required decorator
def eb_officer_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session or session.get('user_type') != 'eb_officer':
            flash('You need to be an EB officer to access this page.', 'danger')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        user_type = request.form['user_type']
        
        # Check if user already exists
        user_exists = User.query.filter_by(username=username).first()
        email_exists = User.query.filter_by(email=email).first()
        
        if user_exists:
            flash('Username already exists. Please choose a different one.', 'danger')
            return redirect(url_for('register'))
        
        if email_exists:
            flash('Email already registered. Please use a different one.', 'danger')
            return redirect(url_for('register'))
        
        # Create new user with correct hash method
        hashed_password = generate_password_hash(password, method='pbkdf2:sha256')
        new_user = User(username=username, email=email, password=hashed_password, user_type=user_type)
        db.session.add(new_user)
        db.session.commit()
        
        flash('Registration successful. Please login.', 'success')
        return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        user = User.query.filter_by(username=username).first()
        
        if not user or not check_password_hash(user.password, password):
            flash('Invalid username or password.', 'danger')
            return redirect(url_for('login'))
        
        session['user_id'] = user.id
        session['username'] = user.username
        session['user_type'] = user.user_type
        
        if user.user_type == 'user':
            return redirect(url_for('dashboard'))
        else:
            return redirect(url_for('eb_dashboard'))
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    user = User.query.get(session['user_id'])
    predictions = Prediction.query.filter_by(user_id=user.id).order_by(Prediction.timestamp.desc()).limit(10).all()
    return render_template('dashboard.html', user=user, predictions=predictions)

@app.route('/prediction', methods=['GET', 'POST'])
@login_required
def prediction():
    if request.method == 'POST':
        # Get form data
        hour = int(request.form['hour'])
        temperature = float(request.form['temperature'])
        humidity = float(request.form['humidity'])
        appliance_usage = float(request.form['appliance_usage'])
        lights = float(request.form['lights'])
        kitchen_load = float(request.form['kitchen_load'])
        laundry_load = float(request.form['laundry_load'])
        ac_usage = float(request.form['ac_usage'])
        other_load = float(request.form['other_load'])
        
        # Calculate total current
        total_current = appliance_usage + lights + kitchen_load + laundry_load + ac_usage + other_load
        
        # Prepare input data
        input_data = {
            'DateTime': '2025-01-15 12:00:00',  # Placeholder
            'Hour': hour,
            'Temperature(°C)': temperature,
            'Humidity(%)': humidity,
            'Appliance_Usage(kWh)': appliance_usage,
            'Lights(kWh)': lights,
            'Kitchen_Load(kWh)': kitchen_load,
            'Laundry_Load(kWh)': laundry_load,
            'AC_Usage(kWh)': ac_usage,
            'Other_Load(kWh)': other_load,
            'Total_Current(kWh)': total_current
        }
        
        # Get predictions
        predictions = predict_consumption(
            input_data, 
            'models/linear_regression_model.pkl', 
            'linear',
            'models/scaler.pkl',
            'models/target_scaler.pkl'
        )
        
        # Check if 24h prediction exceeds threshold
        user = User.query.get(session['user_id'])
        threshold = user.threshold
        exceeded = predictions['Next_24h_Consumption(kWh)'] > threshold
        
        # Save prediction to database
        new_prediction = Prediction(
            user_id=user.id,
            hour=hour,
            temperature=temperature,
            humidity=humidity,
            appliance_usage=appliance_usage,
            lights=lights,
            kitchen_load=kitchen_load,
            laundry_load=laundry_load,
            ac_usage=ac_usage,
            other_load=other_load,
            total_current=total_current,
            next_1h=predictions['Next_1h_Consumption(kWh)'],
            next_12h=predictions['Next_12h_Consumption(kWh)'],
            next_24h=predictions['Next_24h_Consumption(kWh)'],
            exceeded=exceeded
        )
        db.session.add(new_prediction)
        db.session.commit()
        
        # If exceeded, generate recommendation and send alert
        if exceeded:
            # Generate recommendation based on highest consumption factor
            recommendation_data = generate_recommendation(input_data, predictions, threshold)
            
            # Send email alert
            email_sent = send_email_alert(user.email, predictions, threshold, recommendation_data)
            
            if email_sent:
                flash('Email alert sent successfully!', 'success')
            else:
                flash('Failed to send email alert. Please check your email configuration.', 'warning')
            
            return render_template(
                'prediction.html', 
                predictions=predictions, 
                threshold=threshold, 
                exceeded=True, 
                recommendation=recommendation_data
            )
        
        return render_template(
            'prediction.html', 
            predictions=predictions, 
            threshold=threshold, 
            exceeded=False
        )
    
    return render_template('prediction.html')

@app.route('/eb_dashboard')
@eb_officer_required
def eb_dashboard():
    users = User.query.filter_by(user_type='user').all()
    return render_template('eb_dashboard.html', users=users)

@app.route('/user_details/<int:user_id>')
@eb_officer_required
def user_details(user_id):
    user = User.query.get_or_404(user_id)
    predictions = Prediction.query.filter_by(user_id=user_id).order_by(Prediction.timestamp.desc()).limit(20).all()
    return render_template('user_details.html', user=user, predictions=predictions)

@app.route('/update_threshold/<int:user_id>', methods=['POST'])
@eb_officer_required
def update_threshold(user_id):
    user = User.query.get(user_id)
    if not user:
        flash('User not found.', 'danger')
        return redirect(url_for('eb_dashboard'))
    
    new_threshold = float(request.form['threshold'])
    user.threshold = new_threshold
    db.session.commit()
    
    flash(f'Threshold updated for {user.username}.', 'success')
    return redirect(url_for('eb_dashboard'))

# Helper functions
def predict_consumption(input_data, model_path, model_type, scaler_path, target_scaler_path):
    # Load scalers
    scaler = joblib.load(scaler_path)
    target_scaler = joblib.load(target_scaler_path)
    
    # Convert input to DataFrame
    input_df = pd.DataFrame([input_data])
    
    # Add derived features
    input_df['DayOfWeek'] = pd.to_datetime(input_df['DateTime']).dt.dayofweek
    input_df['Month'] = pd.to_datetime(input_df['DateTime']).dt.month
    input_df['IsWeekend'] = (input_df['DayOfWeek'] >= 5).astype(int)
    
    # Select features
    features = ['Hour', 'Temperature(°C)', 'Humidity(%)', 'Appliance_Usage(kWh)', 
                'Lights(kWh)', 'Kitchen_Load(kWh)', 'Laundry_Load(kWh)', 
                'AC_Usage(kWh)', 'Other_Load(kWh)', 'Total_Current(kWh)',
                'DayOfWeek', 'Month', 'IsWeekend']
    
    input_features = input_df[features]
    
    # Scale features
    input_scaled = scaler.transform(input_features)
    
    # Load model and make prediction
    if model_type == 'linear':
        model = joblib.load(model_path)
        pred_scaled = model.predict(input_scaled)
    elif model_type == 'ensemble':
        model = joblib.load(model_path)
        pred_scaled = model.predict(input_scaled)
    elif model_type == 'lstm':
        input_sequence = np.tile(input_scaled, (24, 1))
        input_sequence = input_sequence.reshape(1, 24, len(features))
        model = tf.keras.models.load_model(model_path)
        pred_scaled = model.predict(input_sequence)
    
    # Inverse transform predictions
    predictions = target_scaler.inverse_transform(pred_scaled)
    
    # Format results
    return {
        'Next_1h_Consumption(kWh)': predictions[0, 0],
        'Next_12h_Consumption(kWh)': predictions[0, 1],
        'Next_24h_Consumption(kWh)': predictions[0, 2]
    }

def generate_recommendation(input_data, predictions, threshold):
    # Calculate excess consumption
    excess = predictions['Next_24h_Consumption(kWh)'] - threshold
    reduction_needed = excess * 1.1  # Add 10% buffer
    
    # Identify the highest consumption factor
    consumption_factors = {
        'AC Usage': input_data['AC_Usage(kWh)'],
        'Appliance Usage': input_data['Appliance_Usage(kWh)'],
        'Lights': input_data['Lights(kWh)'],
        'Kitchen Load': input_data['Kitchen_Load(kWh)'],
        'Laundry Load': input_data['Laundry_Load(kWh)'],
        'Other Load': input_data['Other_Load(kWh)']
    }
    
    # Find the factor with the highest consumption
    highest_factor = max(consumption_factors, key=consumption_factors.get)
    highest_value = consumption_factors[highest_factor]
    
    # Generate recommendation based on the highest factor
    if highest_factor == 'AC Usage':
        recommendation = {
            'factor': 'AC Usage',
            'current_value': highest_value,
            'excess': excess,
            'reduction_needed': reduction_needed,
            'recommendation': f'Reduce AC usage by setting temperature 1-2°C higher or using a fan instead',
            'savings': f'Potential savings: {reduction_needed * 0.4:.2f} kWh per day (40% of needed reduction)'
        }
    elif highest_factor == 'Appliance Usage':
        recommendation = {
            'factor': 'Appliance Usage',
            'current_value': highest_value,
            'excess': excess,
            'reduction_needed': reduction_needed,
            'recommendation': f'Turn off unused appliances and unplug devices when not in use',
            'savings': f'Potential savings: {reduction_needed * 0.3:.2f} kWh per day (30% of needed reduction)'
        }
    elif highest_factor == 'Lights':
        recommendation = {
            'factor': 'Lights',
            'current_value': highest_value,
            'excess': excess,
            'reduction_needed': reduction_needed,
            'recommendation': f'Switch to LED bulbs and turn off lights in unoccupied rooms',
            'savings': f'Potential savings: {reduction_needed * 0.2:.2f} kWh per day (20% of needed reduction)'
        }
    elif highest_factor == 'Kitchen Load':
        recommendation = {
            'factor': 'Kitchen Load',
            'current_value': highest_value,
            'excess': excess,
            'reduction_needed': reduction_needed,
            'recommendation': f'Use energy-efficient cooking methods and cover pots while cooking',
            'savings': f'Potential savings: {reduction_needed * 0.25:.2f} kWh per day (25% of needed reduction)'
        }
    elif highest_factor == 'Laundry Load':
        recommendation = {
            'factor': 'Laundry Load',
            'current_value': highest_value,
            'excess': excess,
            'reduction_needed': reduction_needed,
            'recommendation': f'Wash full loads with cold water and air dry when possible',
            'savings': f'Potential savings: {reduction_needed * 0.2:.2f} kWh per day (20% of needed reduction)'
        }
    else:  # Other Load
        recommendation = {
            'factor': 'Other Load',
            'current_value': highest_value,
            'excess': excess,
            'reduction_needed': reduction_needed,
            'recommendation': f'Unplug electronics on standby and use power strips to easily turn off multiple devices',
            'savings': f'Potential savings: {reduction_needed * 0.15:.2f} kWh per day (15% of needed reduction)'
        }
    
    return recommendation

def send_email_alert(email, predictions, threshold, recommendation_data):
    # Email configuration - Replace with your actual email settings
    sender_email = "haripriyaviswa20@gmail.com"
    sender_password = "yxch vago rsel ntcv"
    
    # Create message
    message = MIMEMultipart()
    message["From"] = sender_email
    message["To"] = email  # This is the user's registered email
    message["Subject"] = "Energy Consumption Alert"
    
    # Email body
    body = f"""
    <html>
    <body>
        <h2>Energy Consumption Alert</h2>
        <p>Your predicted energy consumption for the next 24 hours exceeds your threshold limit.</p>
        <ul>
            <li>Predicted 24h consumption: {float(predictions['Next_24h_Consumption(kWh)']):.2f} kWh</li>
            <li>Your threshold: {float(threshold):.2f} kWh</li>
            <li>Excess consumption: {float(recommendation_data['excess']):.2f} kWh</li>
        </ul>
        
        <h3>Primary Factor Causing High Consumption</h3>
        <p><strong>{recommendation_data['factor']}:</strong> {recommendation_data['current_value']:.2f} kWh</p>
        
        <h3>Recommendation to Reduce Consumption</h3>
        <p>{recommendation_data['recommendation']}</p>
        <p><strong>{recommendation_data['savings']}</strong></p>
        
        <p>Please adjust your energy usage to avoid exceeding your limit.</p>
    </body>
    </html>
    """
    
    message.attach(MIMEText(body, "html"))
    
    # Send email
    try:
        # Use Gmail's SMTP server
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(sender_email, sender_password)
        server.sendmail(sender_email, email, message.as_string())
        server.quit()
        print("Email sent successfully")
        return True
    except Exception as e:
        print(f"Failed to send email: {e}")
        return False

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)