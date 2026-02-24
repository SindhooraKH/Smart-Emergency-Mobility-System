class TrafficEngine:
    def __init__(self):
        # Configuration for simulation
        self.density_thresholds = {
            'low': 5,
            'medium': 15,
            'high': 30
        }
        self.base_delay_per_vehicle = 2.5  # Seconds per vehicle in queue

    def get_traffic_density(self, vehicle_count):
        """Estimate traffic density level."""
        if vehicle_count < self.density_thresholds['low']:
            return "Low"
        elif vehicle_count < self.density_thresholds['medium']:
            return "Medium"
        else:
            return "High"

    def calculate_metrics(self, counts, ambulance_detected=False):
        """
        Calculate delay, priority score, and other smart city metrics.
        """
        vehicle_count = counts.get('total_vehicles', 0)
        density = self.get_traffic_density(vehicle_count)
        
        # Predicted delay in minutes
        predicted_delay_sec = vehicle_count * self.base_delay_per_vehicle
        predicted_delay_min = round(predicted_delay_sec / 60, 1)
        
        # Priority Score (0-100)
        # Based on vehicle count and ambulance presence
        priority_score = min(100, (vehicle_count * 2) + (50 if ambulance_detected else 0))
        
        # Time saved (simulated logic for Green Corridor)
        time_saved = 0
        if ambulance_detected:
            # If ambulance is detected, we "save" 40% of the delay time
            time_saved = round(predicted_delay_min * 0.4, 1) or 0.5
            
        return {
            'density': density,
            'delay_min': predicted_delay_min,
            'priority_score': priority_score,
            'time_saved_min': time_saved,
            'status': "Green Corridor Active" if ambulance_detected else "Normal Routing"
        }

    def get_eta(self, distance_km, density):
        """Simulate ETA calculation."""
        speeds = {'Low': 50, 'Medium': 30, 'High': 15}
        avg_speed = speeds.get(density, 30)
        eta_hours = distance_km / avg_speed
        return round(eta_hours * 60, 1)
