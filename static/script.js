const logsContainer = document.getElementById('logs-list');
const fpsValue = document.getElementById('fps-value');
const totalCount = document.getElementById('total-count');
const avgDepth = document.getElementById('avg-depth');
const currentTime = document.getElementById('current-time');

let seenPeople = new Set();
let depthValues = [];
let localLogHistory = [];

// Update clock
setInterval(() => {
    const now = new Date();
    currentTime.textContent = now.toLocaleTimeString();
}, 1000);

// Connect WebSocket
function connectWS() {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/ws`;
    const socket = new WebSocket(wsUrl);

    socket.onmessage = function(event) {
        const message = JSON.parse(event.data);
        if (message.type === 'history') {
            handleHistory(message.data);
        } else if (message.type === 'update') {
            updateUI(message);
        }
    };

    socket.onclose = function() {
        console.log('WS Connection closed. Reconnecting...');
        setTimeout(connectWS, 2000);
    };

    socket.onerror = function(err) {
        console.error('WS Error:', err);
    };
}

function handleHistory(history) {
    logsContainer.innerHTML = '';
    if (history.length === 0) {
        logsContainer.innerHTML = '<div class="no-data">Waiting for detections...</div>';
        return;
    }
    history.forEach(entry => {
        addLogEntry(entry, true);
        seenPeople.add(entry.name);
    });
    totalCount.textContent = seenPeople.size;
}

function updateUI(data) {
    // Update FPS
    fpsValue.textContent = data.fps;

    // Update Depth if any face has it
    if (data.faces && data.faces.length > 0) {
        data.faces.forEach(face => {
            if (face.depth) {
                depthValues.push(face.depth);
                if (depthValues.length > 20) depthValues.shift();
                const avg = Math.round(depthValues.reduce((a, b) => a + b, 0) / depthValues.length);
                avgDepth.textContent = `${avg}mm`;
            }
        });
    }

    // Sync logs from server
    if (data.log_history) {
        data.log_history.reverse().forEach(entry => {
            if (!localLogHistory.includes(entry.id)) {
                addLogEntry(entry);
                seenPeople.add(entry.name);
            }
        });
        totalCount.textContent = seenPeople.size;
    }
}

function addLogEntry(entry, isHistory = false) {
    if (localLogHistory.includes(entry.id)) return;
    
    // Remove "no data" message
    if (logsContainer.querySelector('.no-data')) {
        logsContainer.innerHTML = '';
    }

    const logEntry = document.createElement('div');
    logEntry.className = 'log-entry';
    logEntry.dataset.id = entry.id;

    logEntry.innerHTML = `
        <div class="log-info">
            <span class="log-name">${entry.name}</span>
            <span class="log-time">${entry.time}</span>
        </div>
        <div class="log-meta">
            <span class="log-conf">${entry.conf}%</span>
        </div>
    `;

    if (isHistory) {
        logsContainer.appendChild(logEntry);
    } else {
        logsContainer.prepend(logEntry);
    }
    
    localLogHistory.push(entry.id);
    if (localLogHistory.length > 100) localLogHistory.shift();

    // Keep only last 50 UI elements
    if (logsContainer.children.length > 50) {
        logsContainer.lastElementChild.remove();
    }
}

connectWS();
