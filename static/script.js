// Variables globales DOM (uniquement initialisées si existantes => Home Page)
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const previewZone = document.getElementById('preview-zone');
const imagePreview = document.getElementById('image-preview');
const resetBtn = document.getElementById('reset-btn');
const analyzeBtn = document.getElementById('analyze-btn');
const scannerLaser = document.getElementById('scanner-laser');

const emptyState = document.getElementById('empty-state');
const loadingState = document.getElementById('loading-state');
const resultsData = document.getElementById('results-data');

const statusCard = document.getElementById('status-card');
const statusIcon = document.getElementById('status-icon');
const statusVal = document.getElementById('status-val');
const predVal = document.getElementById('pred-val');
const confVal = document.getElementById('conf-val');
const confPercentage = document.getElementById('conf-percentage');
const confProgress = document.getElementById('conf-progress');
const recText = document.getElementById('rec-text');
const recommendationBox = document.getElementById('recommendation-box');
const recTitleWrap = document.getElementById('rec-title-wrap');
const btnAnalyzeText = document.getElementById('btn_analyze_text');

let currentFile = null;

if(dropZone) {
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) { e.preventDefault(); e.stopPropagation(); }

    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => dropZone.classList.add('dragover'));
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => dropZone.classList.remove('dragover'));
    });

    dropZone.addEventListener('drop', (e) => {
        if (e.dataTransfer.files.length) handleFiles(e.dataTransfer.files[0]);
    });

    dropZone.addEventListener('click', () => fileInput.click());

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length) handleFiles(e.target.files[0]);
    });
}

function handleFiles(file) {
    const lang = getLanguage();
    if (!file.type.startsWith('image/')) {
        alert(translations[lang].error_file);
        return;
    }
    
    currentFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
        imagePreview.src = e.target.result;
        dropZone.classList.add('hidden');
        previewZone.classList.remove('hidden');
        resetBtn.classList.remove('hidden');
        analyzeBtn.disabled = false;
        
        emptyState.classList.remove('hidden');
        resultsData.classList.add('hidden');
        loadingState.classList.add('hidden');
    };
    reader.readAsDataURL(file);
}

window.resetApp = function() {
    if(!dropZone) return; // if not on home page
    const lang = getLanguage();

    currentFile = null;
    fileInput.value = '';
    dropZone.classList.remove('hidden');
    previewZone.classList.add('hidden');
    resetBtn.classList.add('hidden');
    analyzeBtn.disabled = true;
    
    scannerLaser.classList.add('hidden');
    resultsData.classList.add('hidden');
    loadingState.classList.add('hidden');
    emptyState.classList.remove('hidden');
    
    const btnContent = analyzeBtn.querySelector('.btn-content');
    btnContent.innerHTML = `<i class="fa-solid fa-wand-magic-sparkles"></i> <span id="btn_analyze_text" data-i18n="btn_analyze">${translations[lang].btn_analyze}</span>`;
}

if(analyzeBtn) {
    analyzeBtn.addEventListener('click', async () => {
        if (!currentFile) return;
        const lang = getLanguage();

        analyzeBtn.disabled = true;
        const btnContent = analyzeBtn.querySelector('.btn-content');
        btnContent.innerHTML = `<i class="fa-solid fa-compact-disc fa-spin"></i> ${translations[lang].btn_analyzing}`;
        scannerLaser.classList.remove('hidden');
        
        emptyState.classList.add('hidden');
        resultsData.classList.add('hidden');
        loadingState.classList.remove('hidden');

        const formData = new FormData();
        formData.append('file', currentFile);

        try {
            const response = await fetch('/predict', { method: 'POST', body: formData });
            const data = await response.json();
            
            if (data.error) throw new Error(data.error);
            displayReport(data, lang);

        } catch (error) {
            alert(`${translations[lang].error_server} ${error.message}`);
            resetApp();
        } finally {
            analyzeBtn.disabled = true;
            btnContent.innerHTML = `<i class="fa-solid fa-check-double"></i> ${translations[lang].btn_done}`;
            scannerLaser.classList.add('hidden');
            loadingState.classList.add('hidden');
        }
    });
}

function displayReport(data, lang) {
    resultsData.classList.remove('hidden');
    
    statusCard.className = 'result-card';
    confProgress.className = 'progress-fill';
    confProgress.style.width = '0%';
    recommendationBox.className = 'recommendation-box glass-box';
    
    let labelText = data.label; // You could translate the label string dynamically later if you have mapping dictionaries

    if (data.status === 'healthy') {
        statusCard.classList.add('healthy');
        statusIcon.className = 'fa-solid fa-shield-virus';
        statusVal.textContent = translations[lang].status_healthy_val;
        
        predVal.textContent = labelText;
        predVal.className = 'detail-val gradient-text';
        
        confProgress.classList.add('healthy-progress');
        
        recommendationBox.classList.add('healthy-rec');
        recommendationBox.style.borderLeftColor = 'var(--primary)';
        recTitleWrap.innerHTML = `<i class="fa-solid fa-leaf"></i> <span id="rec-title" data-i18n="rec_title_healthy">${translations[lang].rec_title_healthy}</span>`;
        recText.textContent = translations[lang].rec_text_healthy;
        recText.setAttribute('data-i18n', 'rec_text_healthy');
    } else {
        statusCard.classList.add('diseased');
        statusIcon.className = 'fa-solid fa-triangle-exclamation';
        statusVal.textContent = translations[lang].status_diseased_val;
        
        predVal.textContent = labelText;
        predVal.className = 'detail-val';
        predVal.style.color = 'var(--danger)';
        
        confProgress.classList.add('diseased-progress');
        
        recommendationBox.classList.add('diseased-rec');
        recommendationBox.style.borderLeftColor = 'var(--danger)';
        recTitleWrap.innerHTML = `<i class="fa-solid fa-biohazard"></i> <span id="rec-title" data-i18n="rec_title_diseased">${translations[lang].rec_title_diseased}</span>`;
        recText.textContent = translations[lang].rec_text_diseased;
        recText.setAttribute('data-i18n', 'rec_text_diseased');
    }

    confVal.textContent = data.confidence + '%';
    confPercentage.textContent = data.confidence + '%';
    
    setTimeout(() => {
        confProgress.style.width = data.confidence + '%';
    }, 150);
}
