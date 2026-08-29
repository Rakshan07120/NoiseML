// Microphone noise measurement for NoiseML
// Uses Web Audio API to estimate environmental noise level from laptop microphone

let audioContext = null;
let analyser = null;
let microphone = null;
let animationFrameId = null;

// Get DOM elements
const noiseInput = document.getElementById('noise_db');
const measureBtn = document.getElementById('measure_noise');
const stopBtn = document.getElementById('stop_measure');
const statusSpan = document.getElementById('noise_status');
const sourceSelect = document.getElementById('source');

// Get input constraints
const minDb = parseFloat(noiseInput.min) || 20;
const maxDb = parseFloat(noiseInput.max) || 130;

// Calibration offset from config (set in template)
const calibrationOffset = window.MIC_CALIBRATION_OFFSET_DB || 0;

// Smoothing: average over recent samples
const sampleBuffer = [];
const bufferSize = 10; // Number of samples to average

// Initialize
function init() {
  measureBtn.disabled = false;
  stopBtn.style.display = 'none';
  statusSpan.textContent = 'You can enter the value manually or use the microphone.';
}

// Start measurement
async function startMeasurement() {
  try {
    // Request microphone access with constraints to disable browser audio processing
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false
      }
    });

    // Set up audio context
    audioContext = new (window.AudioContext || window.webkitAudioContext)();
    // Resume the audio context (required in modern browsers after user gesture)
    await audioContext.resume();

    analyser = audioContext.createAnalyser();
    analyser.fftSize = 2048;
    const bufferLength = analyser.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLength);

    // Connect microphone to analyser
    microphone = audioContext.createMediaStreamSource(stream);
    microphone.connect(analyser);

    // Update UI
    measureBtn.disabled = true;
    stopBtn.style.display = 'inline-block';
    statusSpan.textContent = 'Measuring... Speak into microphone.';

    // Set source to sensor
    sourceSelect.value = 'sensor';

    // Start animation loop
    updateNoiseLevel();

  } catch (err) {
    console.error('Microphone access error:', err);
    statusSpan.textContent = 'Microphone access denied or not available.';
    measureBtn.disabled = false;
    stopBtn.style.display = 'none';
  }
}

// Stop measurement
function stopMeasurement() {
  // Cancel animation frame
  if (animationFrameId) {
    cancelAnimationFrame(animationFrameId);
    animationFrameId = null;
  }

  // Close audio context to release microphone
  if (audioContext) {
    audioContext.close();
    audioContext = null;
  }

  // Disconnect microphone
  if (microphone) {
    microphone.disconnect();
    microphone = null;
  }

  // Reset UI
  measureBtn.disabled = false;
  stopBtn.style.display = 'none';
  statusSpan.textContent = 'Measurement stopped. You can enter the value manually or use the microphone.';

  // Keep source as sensor? Actually, when stopping we might want to keep it as sensor if the user has a valid reading.
  // But the spec says: only microphone measurement should set source="sensor".
  // When stopping, we leave the source as sensor (the last measured value) so the user can save it.
}

// Update noise level from microphone
function updateNoiseLevel() {
  if (!analyser) {
    stopMeasurement();
    return;
  }

  // Get time domain data as floats between -1 and 1
  const buffer = new Float32Array(analyser.fftSize);
  analyser.getFloatTimeDomainData(buffer);

  // Calculate RMS
  let sum = 0;
  for (let i = 0; i < buffer.length; i++) {
    sum += buffer[i] * buffer[i];
  }
  const rms = Math.sqrt(sum / buffer.length);

  // Convert to dBFS (assuming full scale is +/-1)
  // Avoid log of zero
  let dbFS = -Infinity;
  if (rms > 0) {
    dbFS = 20 * Math.log10(rms);
  }

  // Apply calibration offset to get estimated environmental dB
  let estimatedDb = dbFS + calibrationOffset;

  // Clamp to valid range
  estimatedDb = Math.max(minDb, Math.min(maxDb, estimatedDb));

  // Smooth by averaging with recent samples
  sampleBuffer.push(estimatedDb);
  if (sampleBuffer.length > bufferSize) {
    sampleBuffer.shift();
  }

  const avg = sampleBuffer.reduce((a, b) => a + b, 0) / sampleBuffer.length;

  // Update input (rounded to 1 decimal place)
  noiseInput.value = avg.toFixed(1);

  // Continue animation
  animationFrameId = requestAnimationFrame(updateNoiseLevel);
}

// Event listeners
measureBtn.addEventListener('click', startMeasurement);
stopBtn.addEventListener('click', stopMeasurement);

// Initialize on load
init();