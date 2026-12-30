const translations = {
    fr: {
        "nav_home": "Accueil",
        "nav_about": "À Propos",
        "model_name": "Modèle ResNet-18",
        "system_ready": "En Ligne",

        "title_main": "Diagnostic Végétal <span class='gradient-text'>Avancé</span>",
        "subtitle": "Propulsé par le Deep Learning pour une analyse instantanée de vos cultures.",
        "panel_input": "Source d'Analyse",
        "btn_reset": "Réinitialiser",
        "drag_drop_title": "Glissez votre feuillage ici",
        "drag_drop_sub": "ou cliquez pour parcourir (Max 5MB)",
        "btn_analyze": "Lancer l'IA Diagnostique",
        
        "panel_result": "Rapport d'Inférence",
        "empty_state_text": "L'IA attend votre image pour livrer son verdict.",
        "loading_title": "Réseau de Neurones Actif...",
        "loading_step": "Extraction des caractéristiques profondes",
        
        "status_label": "Bilan de Santé",
        "status_healthy_val": "Excellente",
        "status_diseased_val": "Alerte Maladie",
        
        "detail_ai_label": "Identification",
        "detail_ai_conf": "Précision IA",
        "conf_score_label": "Score de Certitude",
        
        "rec_title_healthy": "Santé Optimale",
        "rec_text_healthy": "L'analyse ne révèle aucun pathogène. La morphologie foliaire est parfaite. Poursuivez vos soins actuels.",
        "rec_title_diseased": "Action Urgente Requise",
        "rec_text_diseased": "Des signatures pathologiques majeures ont été détectées. Isolez ce plant immédiatement et appliquez un traitement ciblé.",

        // Javascript Dynamic
        "btn_analyzing": "Traitement Neuronal...",
        "btn_done": "Diagnostic Terminé",
        "error_file": "Veuillez sélectionner une image valide.",

        // About Page
        "about_title": "À Propos du <span class='gradient-text'>Projet</span>",
        "about_subtitle": "Découvrez la technologie et l'équipe derrière cette solution.",
        "mission_title": "Notre Mission",
        "mission_text": "AgriScan AI est une solution novatrice conçue pour aider les agriculteurs à diagnostiquer rapidement et précisément les maladies des plantes. Grâce aux modèles d'apprentissage profond (ResNet-18), nous offrons un outil de pointe accessible pour protéger les cultures.",
        "team_title": "L'équipe de Réalisation",
        "team_subtitle": "Ce projet a été imaginé et construit avec passion par :",
        "team_farid": "Farid Farchi",
        "team_hanane": "Hanane Morakib",
        "team_hafsa": "Hafsa Lagmihi"
    },
    ar: {
        "nav_home": "الرئيسية",
        "nav_about": "حول المشروع",
        "model_name": "نموذج ResNet-18",
        "system_ready": "متصل والأنظمة جاهزة",

        "title_main": "التشخيص النباتي <span class='gradient-text'>المتقدم</span>",
        "subtitle": "مدعوم بالتعلم العميق لتحليل فوري وعالي الدقة لمحاصيلك الزراعية.",
        "panel_input": "مصدر الصورة",
        "btn_reset": "تحليل جديد",
        "drag_drop_title": "اسحب أو أضف صورة الورقة هنا",
        "drag_drop_sub": "أو انقر لتصفح ملفاتك (الحد الأقصى 5MB)",
        "btn_analyze": "بدء التشخيص الذكي",
        
        "panel_result": "تقرير الاستنتاج",
        "empty_state_text": "الذكاء الاصطناعي ينتظر التحميل لتقديم تقريره.",
        "loading_title": "الشبكة العصبية نشطة الآن...",
        "loading_step": "استخراج المعالم والأنماط العميقة للورقة",
        
        "status_label": "الحالة الصحية",
        "status_healthy_val": "جاهزية ممتازة",
        "status_diseased_val": "تنبيه خطير",
        
        "detail_ai_label": "التصنيف",
        "detail_ai_conf": "مستوى الدقة",
        "conf_score_label": "نسبة اليقين",
        
        "rec_title_healthy": "المحصول في حالة جيدة",
        "rec_text_healthy": "لا يكشف التحليل عن أي مسببات للأمراض. شكل الورقة سليم تماما. يرجى الاستمرار في العناية الحالية.",
        "rec_title_diseased": "مطلوب إجراء أو تدخل عاجل",
        "rec_text_diseased": "تم اكتشاف علامات مرضية بارزة في الورقة. يرجى عزل هذه النبتة فوراً وتطبيق العلاج الفعال (مبيد).",

        // Javascript Dynamic
        "btn_analyzing": "جاري المعالجة المعقدة...",
        "btn_done": "اكتمل التشخيص بنجاح",
        "error_file": "يرجى اختيار صورة صحيحة بصيغة مناسبة.",

        // About Page
        "about_title": "حول <span class='gradient-text'>المشروع</span>",
        "about_subtitle": "اكتشف التكنولوجيا والفريق الذي يقف وراء هذا الحل.",
        "mission_title": "مهمتنا وهدفنا",
        "mission_text": "أغري سكان (AgriScan AI) هو حل مبتكر يسعى لمساعدة المزارعين على تشخيص أمراض النباتات و المزروعات بدقة وبسرعة. بفضل قوة التعلم الآلي ونماذج ResNet-18، نقدم أداة متطورة لحماية المحاصيل.",
        "team_title": "فريق الإنجاز",
        "team_subtitle": "تم إنجاز وتطوير هذا النظام بكل احترافية من قبل:",
        "team_farid": "فريد فارشي",
        "team_hanane": "حنان مراكيب",
        "team_hafsa": "حفصة الأڭمِيحِي"
    }
};

function getLanguage() {
    return localStorage.getItem('lang') || 'fr';
}

function setLanguage(lang) {
    localStorage.setItem('lang', lang);
    applyLanguage(lang);
    if(typeof window.resetApp === 'function') {
        window.resetApp(); // reset state to properly show new lang defaults
    }
}

function initTranslations() {
    const lang = getLanguage();
    applyLanguage(lang);
}

function applyLanguage(lang) {
    document.documentElement.dir = (lang === 'ar') ? 'rtl' : 'ltr';
    document.documentElement.lang = lang;
    
    document.querySelectorAll('[data-i18n]').forEach(el => {
        const key = el.getAttribute('data-i18n');
        if (translations[lang] && translations[lang][key]) {
            el.innerHTML = translations[lang][key];
        }
    });

    const arBtn = document.getElementById('lang-ar');
    const frBtn = document.getElementById('lang-fr');
    if(arBtn && frBtn) {
        if(lang === 'ar') {
            arBtn.classList.add('active');
            frBtn.classList.remove('active');
        } else {
            frBtn.classList.add('active');
            arBtn.classList.remove('active');
        }
    }
}

document.addEventListener('DOMContentLoaded', () => {
    initTranslations();
});
