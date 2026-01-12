// State management
let currentFileData = null;

// Update file status text when a file is selected
document.getElementById('fileInput').addEventListener('change', function(e) {
    const fileName = e.target.files[0]?.name || "No selection";
    document.getElementById('file-status').innerText = fileName;

    // Reset UI if a new file is picked
    document.getElementById('detect-msg').innerText = "";
});

/**
 * Main Orchestrator: Uploads and then triggers Analysis
 */
async function triggerAnalysis() {
    const fileInput = document.getElementById('fileInput');
    const btn = document.getElementById('analyze-btn');
    const summaryContent = document.getElementById('summary-content');
    const analysisSection = document.getElementById('analysis-section');

    if (!fileInput.files[0]) {
        alert("Please select a file first.");
        return;
    }

    // UI Feedback: Start Processing
    btn.innerText = "Processing...";
    btn.disabled = true;
    summaryContent.innerHTML = '<p class="text-gray-400 italic">Ollama is analyzing your file...</p>';

    const formData = new FormData();
    formData.append('file', fileInput.files[0]);

    try {
        // 1. Upload Phase
        const uploadRes = await fetch('/api/upload', {
            method: 'POST',
            body: formData
        });
        if (!uploadRes.ok) throw new Error("Upload failed");

        currentFileData = await uploadRes.json();

        // Update type label in UI
        document.getElementById('detect-msg').innerText = `Detected: ${currentFileData.file_type.toUpperCase()}`;
        document.getElementById('file-type-label').innerText = currentFileData.file_type.toUpperCase();

        showProgressBar();
        pollProgress(currentFileData.file_id);

        // 2. Analysis Phase (Summary Generation)
        const analyzeRes = await fetch('/api/analyze', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(currentFileData)
        });
        if (!analyzeRes.ok) throw new Error("Analysis failed");

        const analysisResult = await analyzeRes.json();

        // 3. Reveal UI and Populate Content
        summaryContent.innerText = analysisResult.summary;
        // Set the file description as the main title
        document.getElementById('file-description-title').innerText = analysisResult.file_description || 'Executive Summary';
        analysisSection.classList.remove('hidden');

        // Scroll to analysis section smoothly
        analysisSection.scrollIntoView({ behavior: 'smooth' });

        btn.innerText = "Analysis Complete";

    } catch (err) {
        console.error(err);
        alert("System Error: " + err.message);
        btn.innerText = "Start Analysis";
        btn.disabled = false;
    }
}

/**
 * Chat Logic: Handles user questions
 */
async function sendChat() {
    const input = document.getElementById('chatInput');
    const chatWin = document.getElementById('chat-window');
    const question = input.value.trim();

    if (!question || !currentFileData) return;

    // Add User Bubble
    chatWin.innerHTML += `
        <div class="flex justify-end">
            <div class="bg-blue-600 text-white px-4 py-2 rounded-2xl rounded-tr-none max-w-[80%]">
                ${question}
            </div>
        </div>`;

    input.value = "";
    chatWin.scrollTop = chatWin.scrollHeight;

    try {
        const res = await fetch('/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                file_id: currentFileData.file_id,
                question: question
            })
        });
        const data = await res.json();

        // Add AI Bubble
        chatWin.innerHTML += `
            <div class="flex justify-start">
                <div class="bg-gray-100 text-gray-800 px-4 py-2 rounded-2xl rounded-tl-none max-w-[80%]">
                    ${data.response}
                </div>
            </div>`;

        chatWin.scrollTop = chatWin.scrollHeight;
    } catch (err) {
        chatWin.innerHTML += `<div class="text-red-500 text-xs text-center">Failed to get response.</div>`;
    }
}

/**
 * Enter key listener for chat
 */
function handleChatKey(e) {
    if (e.key === 'Enter') sendChat();
}

/**
 * Download functionality
 */
async function downloadSummary() {
    const content = document.getElementById('summary-content').innerText;
    if (!content) return;

    try {
        const res = await fetch('/api/download-summary', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ summary: content })
        });
        const blob = await res.blob();
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `Executive_Summary_${currentFileData.filename}.txt`;
        document.body.appendChild(a);
        a.click();
        a.remove();
    } catch (err) {
        alert("Download failed.");
    }
}



function showProgressBar() {
  document.getElementById('progress-container').classList.remove('hidden');
  updateProgressBar(0);
}



function hideProgressBar() {
  document.getElementById('progress-container').classList.add('hidden');
}


function updateProgressBar(percent) {
  document.getElementById('progress-bar').style.width = percent + '%';
  document.getElementById('progress-label').innerText = `Processing... ${percent}%`;
}


function pollProgress(file_id) {
  fetch(`/api/progress?file_id=${file_id}`)
  .then(res=> res.json())
  .then(data=> {
      updateProgressBar(data.progress);
      if (data.progressr < 100) {
        setTimeout(() => pollProgress(file_id), 1000);
      } else {
        setTimeout(hideProgressBar, 1000);
      }
    });
}



// When you start analysis (after upload), call:




