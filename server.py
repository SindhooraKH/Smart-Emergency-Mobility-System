from flask import Flask, render_template, request, jsonify, Response
import os
import cv2
import time
import json
import threading
from vision.detector import VisionDetector
from intelligence.traffic_engine import TrafficEngine

app = Flask(__name__)

# Core Components
detector = VisionDetector()
engine = TrafficEngine()

# Simulation State
sim_state = {
    'camera_id': 'CAM-08A',
    'location': 'Downtown Junction',
    'gps': [12.9716, 77.5946],
    'is_ambulance_detected': False,
    'traffic_data': {
        'count': 0,
        'density': 'Low',
        'priority': 0,
        'delay': 0,
        'time_saved': 0
    },
    'logs': [],
    'corridor_active': False
}

# Camera GPS Mapping
CAMERAS = [
    {'id': 'CAM-08A', 'name': 'City Center', 'gps': [12.9716, 77.5946]},
    {'id': 'CAM-12B', 'name': 'Green Avenue', 'gps': [12.9750, 77.6000]},
    {'id': 'CAM-05C', 'name': 'Hospital Zone', 'gps': [12.9800, 77.6100]}
]

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/status')
def get_status():
    return jsonify(sim_state)

@app.route('/api/cameras')
def get_cameras():
    return jsonify(CAMERAS)

@app.route('/api/simulate', methods=['POST'])
def run_simulation():
    # In a real app, this would process an uploaded video or stream
    # Here we simulate detection events for the dashboard demonstration
    data = request.json
    scenario = data.get('scenario', 'default')
    
    # Reset state for new simulation
    sim_state['corridor_active'] = False
    sim_state['is_ambulance_detected'] = False
    sim_state['logs'].append(f"Started simulation: {scenario}")
    
    return jsonify({'status': 'started', 'scenario': scenario})

@app.route('/api/mock_detect')
def mock_detect():
    """Endpoint to trigger a mock detection for presentation mode."""
    sim_state['is_ambulance_detected'] = True
    sim_state['corridor_active'] = True
    sim_state['traffic_data']['count'] = 18
    sim_state['traffic_data']['density'] = 'High'
    sim_state['traffic_data']['priority'] = 92
    sim_state['traffic_data']['delay'] = 4.2
    sim_state['traffic_data']['time_saved'] = 1.8
    
    sim_state['logs'].append("Ambulance detected at City Center Junction")
    sim_state['logs'].append("Green Corridor Activated - Signals Override Started")
    sim_state['logs'].append("Traffic cleared - ETA reduced by 2 mins")
    
    return jsonify({'status': 'emergency_triggered'})

@app.route('/api/reset')
def reset():
    sim_state['is_ambulance_detected'] = False
    sim_state['corridor_active'] = False
    sim_state['traffic_data'] = {'count': 0, 'density': 'Low', 'priority': 0, 'delay': 0, 'time_saved': 0}
    sim_state['logs'] = ["System reset to idle"]
    return jsonify({'status': 'reset'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
