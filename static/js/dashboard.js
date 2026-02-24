document.addEventListener('DOMContentLoaded', function() {
    // 1. Initialize Map
    const map = L.map('map').setView([12.9716, 77.5946], 15);
    
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
        attribution: '© OpenStreetMap contributors'
    }).addTo(map);

    let markers = {};
    let ambulanceMarker = null;
    let corridorPath = null;

    // 2. Fetch Camera Locations
    fetch('/api/cameras')
        .then(res => res.json())
        .then(cameras => {
            cameras.forEach(cam => {
                const marker = L.circleMarker(cam.gps, {
                    color: '#38bdf8',
                    fillColor: '#38bdf8',
                    fillOpacity: 0.6,
                    radius: 8
                }).addTo(map);
                
                marker.bindPopup(`<b>${cam.id}</b><br>${cam.name}`);
                markers[cam.id] = marker;
            });
        });

    // 3. Update Loop
    function updateDashboard() {
        fetch('/api/status')
            .then(res => res.json())
            .then(data => {
                // Update UI Labels
                document.getElementById('val-cam-id').innerText = data.camera_id;
                document.getElementById('val-ambulance').innerText = data.is_ambulance_detected ? 'Yes' : 'No';
                document.getElementById('val-count').innerText = data.traffic_data.count;
                document.getElementById('val-density').innerText = data.traffic_data.density;
                document.getElementById('val-priority').innerText = data.traffic_data.priority;
                document.getElementById('val-eta').innerText = data.is_ambulance_detected ? '4.2m' : '--';
                document.getElementById('val-saved').innerText = data.traffic_data.time_saved + 'm';

                // Handle Corridor Visuals
                const alertBox = document.getElementById('corridor-alert');
                if (data.corridor_active) {
                    alertBox.classList.remove('hidden');
                    // Change signal markers to green on map
                    Object.values(markers).forEach(m => m.setStyle({color: '#22c55e', fillColor: '#22c55e'}));
                    
                    // Draw Red Corridor Route
                    if(!corridorPath) {
                         const routePoints = [
                            [12.9716, 77.5946],
                            [12.9750, 77.6000],
                            [12.9800, 77.6100]
                         ];
                         corridorPath = L.polyline(routePoints, {color: 'red', weight: 6, opacity: 0.7, dashArray: '10, 10'}).addTo(map);
                         map.fitBounds(corridorPath.getBounds());
                    }
                } else {
                    alertBox.classList.add('hidden');
                    Object.values(markers).forEach(m => m.setStyle({color: '#38bdf8', fillColor: '#38bdf8'}));
                    if(corridorPath) { map.removeLayer(corridorPath); corridorPath = null; }
                }

                // Update Logs
                const logList = document.getElementById('log-list');
                logList.innerHTML = '';
                data.logs.slice(-10).reverse().forEach(log => {
                    const li = document.createElement('li');
                    li.innerText = log;
                    logList.appendChild(li);
                });
            });
    }

    // 4. Controls
    document.getElementById('btn-mock').addEventListener('click', () => {
        fetch('/api/mock_detect');
    });

    document.getElementById('btn-reset').addEventListener('click', () => {
        fetch('/api/reset');
    });

    // Clock
    setInterval(() => {
        const now = new Date();
        document.getElementById('clock').innerText = now.toLocaleTimeString();
    }, 1000);

    // Initial and periodic update
    updateDashboard();
    setInterval(updateDashboard, 1000);
});
