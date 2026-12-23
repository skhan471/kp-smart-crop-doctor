(function () {
  "use strict";

  const MAX_COMPRESSED_BYTES = 250 * 1024; // <= 250 KB for rural 3G reliability

  const UI_STRINGS = {
    en: {
      dir: "ltr",
      hdrTitle: "KP Smart Crop Doctor",
      hdrSub: "Low-Bandwidth Crop Health Companion for Khyber Pakhtunkhwa",
      lblZone: "KP District / Agro-Ecological Zone",
      tabScan: "📷 Leaf Check",
      tabAsk: "💬 Ask Expert",
      tabJournal: "📒 My Farm Journal",
      guideTip: "📸 Hold phone 15–20 cm from one single leaf in natural daylight.",
      lblChoosePhoto: "Take or Select Leaf Photo",
      lblScanCrop: "Crop Being Checked (Required)",
      lblAttachField: "Save Scan to Field (Optional)",
      lblScanNotes: "Field Notes (Optional)",
      lblGradcamOpt: "Include Grad-CAM Heatmap for Officer Review (+~60 KB)",
      runScanBtn: "Analyze Leaf Photo",
      analyzing: "Compressing & analyzing photo...",
      lblAskCrop: "Crop (Optional — Auto-Detected if Named)",
      lblAskTopic: "Topic Filter (Optional)",
      lblAskQuery: "Question (English, Urdu, Roman Urdu, or Pashto)",
      runAskBtn: "Get Grounded Advisory",
      loadingAsk: "Checking KP knowledge base...",
      hdrProfile: "Farmer Profile",
      lblFarmerName: "Farmer Name",
      createFarmerBtn: "Create Farmer Profile",
      hdrFields: "Add Crop Field",
      lblFieldName: "Field / Plot Name",
      lblFieldCrop: "Crop",
      lblFieldArea: "Area (Kanal)",
      createFieldBtn: "Add Field",
      hdrTimeline: "Field Health Timeline & Treatment Log",
      lblSelectField: "Select Field",
      refreshTimelineBtn: "Refresh Timeline",
      logTreatmentBtn: "Save Treatment Log",
      readAloud: "🔊 Listen",
      officerTitle: "For Agriculture Officer (Grad-CAM & Technical Details)",
      unverifiedBadge: "⚠️ Unverified Legacy Source (Confirm Locally)",
      verifiedBadge: "✅ Verified Official / Agronomist Source",
      healthyBadge: "Healthy Leaf Check",
      retakeTitle: "Photo Quality Check Failed — Retake Needed",
      oodTitle: "Uncertain / Unsupported Crop — Do Not Spray Blindly",
      symptomsTitle: "Key Symptoms",
      managementTitle: "Recommended IPM & Management",
      preventionTitle: "Prevention & Cultural Steps",
      citationsTitle: "Provenance Citations",
    },
    ur: {
      dir: "rtl",
      hdrTitle: "کے پی سمارٹ کراپ ڈاکٹر",
      hdrSub: "خیبر پختونخوا کے کسانوں کے لیے تیز اور تصدیق شدہ فصل معاون نظام",
      lblZone: "خیبر پختونخوا کا زرعی زون / ضلع",
      tabScan: "📷 پتے کا معائنہ",
      tabAsk: "💬 ماہر سے پوچھیں",
      tabJournal: "📒 میرا کھیت رجسٹر",
      guideTip: "📸 دن کی قدرتی روشنی میں کیمرہ ایک پتے سے 15 تا 20 سینٹی میٹر فاصلے پر رکھیں۔",
      lblChoosePhoto: "پتے کی تصویر بنائیں یا منتخب کریں",
      lblScanCrop: "فصل منتخب کریں (لازمی)",
      lblAttachField: "کھیت کے ریکارڈ میں محفوظ کریں (اختیاری)",
      lblScanNotes: "کھیت کے مشاہدات (اختیاری)",
      lblGradcamOpt: "زرعی افسر کے لیے حرارتی نقشہ (Grad-CAM) شامل کریں",
      runScanBtn: "پتے کا تجزیہ کریں",
      analyzing: "تصویر کو کمپریس کر کے تجزیہ کیا جا رہا ہے...",
      lblAskCrop: "فصل (اختیاری — سوال سے خودکار پہچان)",
      lblAskTopic: "موضوع (اختیاری)",
      lblAskQuery: "زرعی سوال (انگریزی، اردو، رومن اردو یا پشتو میں)",
      runAskBtn: "تصدیق شدہ مشورہ حاصل کریں",
      loadingAsk: "تصدیق شدہ زرعی ذخیرے سے تلاش جاری ہے...",
      hdrProfile: "کسان پروفائل",
      lblFarmerName: "کسان کا نام",
      createFarmerBtn: "کسان پروفائل بنائیں",
      hdrFields: "نیا کھیت شامل کریں",
      lblFieldName: "کھیت کا نام",
      lblFieldCrop: "فصل",
      lblFieldArea: "رقبہ (کنال)",
      createFieldBtn: "کھیت محفوظ کریں",
      hdrTimeline: "کھیت کی صحت کا ریکارڈ اور تدارک لاگ",
      lblSelectField: "کھیت منتخب کریں",
      refreshTimelineBtn: "ریکارڈ تازہ کریں",
      logTreatmentBtn: "علاج / اقدام محفوظ کریں",
      readAloud: "🔊 سنیں",
      officerTitle: "محکمہ زراعت کے افسر کے لیے (Grad-CAM اور تکنیکی تفصیل)",
      unverifiedBadge: "⚠️ غیر تصدیق شدہ پرانا ماخذ (مقامی تصدیق ضروری)",
      verifiedBadge: "✅ تصدیق شدہ سرکاری ماخذ",
      healthyBadge: "صحت مند پتے کی جانچ",
      retakeTitle: "تصویر واضح نہیں — براہ کرم دوبارہ تصویر بنائیں",
      oodTitle: "غیر یقینی / غیر معاون فصل — اندازے سے اسپرے ہرگز نہ کریں",
      symptomsTitle: "اہم علامات",
      managementTitle: "تجویز کردہ آئی پی ایم اور تدارک",
      preventionTitle: "حفاظتی تدابیر",
      citationsTitle: "مستند حوالہ جات",
    },
    ps: {
      dir: "rtl",
      hdrTitle: "خېبر پښتونخوا سمارټ کراپ ډاکټر",
      hdrSub: "د کم انټرنیټ لپاره د خېبر پښتونخوا د بزګرانو کرنیز مرستندوی سیسټم",
      lblZone: "د خېبر پښتونخوا کرنیز زون / ولسوالي",
      tabScan: "📷 د پاڼې معاینه",
      tabAsk: "💬 پوښتنه وکړئ",
      tabJournal: "📒 زما د کروندې کتابچه",
      guideTip: "📸 په روښانه ورځنۍ رڼا کې کمره د یوې پاڼې څخه ۱۵ تر ۲۰ سانتي مترو پورې ونیسئ.",
      lblChoosePhoto: "د پاڼې عکس واخلئ یا وټاکئ",
      lblScanCrop: "د معاینې کښت وټاکئ (اړین)",
      lblAttachField: "کروندې ته ثبت کړئ (اختیاري)",
      lblScanNotes: "د کروندې یادښت (اختیاري)",
      lblGradcamOpt: "د کرنې افسر لپاره د Grad-CAM نقشه شامله کړئ",
      runScanBtn: "انځور وڅېړئ",
      analyzing: "عکس کوچنی کېږي او معاینه روانه ده...",
      lblAskCrop: "کښت (اختیاري — له پوښتنې پېژندنه)",
      lblAskTopic: "موضوع (اختیاري)",
      lblAskQuery: "کرنیزه پوښتنه (پښتو، اردو، رومن اردو یا انګلیسي)",
      runAskBtn: "مستند مشوره ترلاسه کړئ",
      loadingAsk: "د کرنې له مستندې زیرمې پلټنه روانه ده...",
      hdrProfile: "د بزګر پېژندپاڼه",
      lblFarmerName: "د بزګر نوم",
      createFarmerBtn: "پروفایل جوړ کړئ",
      hdrFields: "نوې کرونده اضافه کړئ",
      lblFieldName: "د کروندې نوم",
      lblFieldCrop: "کښت",
      lblFieldArea: "مساحت (کنال)",
      createFieldBtn: "کرونده ثبت کړئ",
      hdrTimeline: "د کروندې د روغتیا تاریخچه او اقدامات",
      lblSelectField: "کرونده وټاکئ",
      refreshTimelineBtn: "تاریخچه تازه کړئ",
      logTreatmentBtn: "اقدام / درملنه ثبت کړئ",
      readAloud: "🔊 واورئ",
      officerTitle: "د کرنې افسر لپاره (Grad-CAM او تخنیکي معلومات)",
      unverifiedBadge: "⚠️ پخوانۍ ناثابته سرچینه (سیمه ییزه تصدیق وکړئ)",
      verifiedBadge: "✅ تصدیق شوې رسمي سرچینه",
      healthyBadge: "د روغې پاڼې معاینه",
      retakeTitle: "د عکس کیفیت سم نه دی — بل روښانه عکس واخلئ",
      oodTitle: "ناڅرګنده یا غیر ملاتړ شوې کښت — په اټکل سره سپرې مه کوئ",
      symptomsTitle: "مهمې نښې",
      managementTitle: "وړاندیز شوی IPM او کنټرول",
      preventionTitle: "وقایوي تدابیر",
      citationsTitle: "مستند مراجع",
    },
  };

  let currentLang = "en";
  let compressedBlob = null;
  let activeFarmerId = localStorage.getItem("kp_farmer_id") || "";
  let cachedFields = [];

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function t(key) {
    return (UI_STRINGS[currentLang] && UI_STRINGS[currentLang][key]) || UI_STRINGS.en[key] || key;
  }

  function applyLanguage(lang) {
    currentLang = lang;
    const dict = UI_STRINGS[lang] || UI_STRINGS.en;
    document.documentElement.lang = lang;
    document.documentElement.dir = dict.dir;

    document.querySelectorAll(".chip-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.lang === lang);
    });

    const ids = [
      ["hdrTitle", "hdrTitle"],
      ["hdrSub", "hdrSub"],
      ["lblZone", "lblZone"],
      ["tabScanBtn", "tabScan"],
      ["tabAskBtn", "tabAsk"],
      ["tabJournalBtn", "tabJournal"],
      ["guideTip", "guideTip"],
      ["lblScanCrop", "lblScanCrop"],
      ["lblChoosePhoto", "lblChoosePhoto"],
      ["lblAttachField", "lblAttachField"],
      ["lblScanNotes", "lblScanNotes"],
      ["lblGradcamOpt", "lblGradcamOpt"],
      ["runScanBtn", "runScanBtn"],
      ["lblAskCrop", "lblAskCrop"],
      ["lblAskTopic", "lblAskTopic"],
      ["lblAskQuery", "lblAskQuery"],
      ["runAskBtn", "runAskBtn"],
      ["hdrProfile", "hdrProfile"],
      ["lblFarmerName", "lblFarmerName"],
      ["createFarmerBtn", "createFarmerBtn"],
      ["hdrFields", "hdrFields"],
      ["lblFieldName", "lblFieldName"],
      ["lblFieldCrop", "lblFieldCrop"],
      ["lblFieldArea", "lblFieldArea"],
      ["createFieldBtn", "createFieldBtn"],
      ["hdrTimeline", "hdrTimeline"],
      ["lblSelectField", "lblSelectField"],
      ["refreshTimelineBtn", "refreshTimelineBtn"],
      ["logTreatmentBtn", "logTreatmentBtn"],
    ];
    ids.forEach(([domId, key]) => {
      const node = document.getElementById(domId);
      if (node) node.textContent = t(key);
    });
  }

  async function compressImageForRuralUpload(file) {
    const dataUrl = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = reject;
      reader.readAsDataURL(file);
    });
    const img = await new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = reject;
      image.src = dataUrl;
    });

    let maxDim = 896;
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d");

    for (const dim of [896, 640, 448]) {
      maxDim = dim;
      const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
      canvas.width = Math.max(128, Math.round(img.width * scale));
      canvas.height = Math.max(128, Math.round(img.height * scale));
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

      for (const quality of [0.82, 0.65, 0.50, 0.35]) {
        const blob = await new Promise((res) => canvas.toBlob(res, "image/jpeg", quality));
        if (blob && blob.size <= MAX_COMPRESSED_BYTES) {
          return blob;
        }
      }
    }
    return await new Promise((res) => canvas.toBlob(res, "image/jpeg", 0.35));
  }

  function addSpeechButton(container, speechText) {
    if (!("speechSynthesis" in window) || !speechText) return;
    const voices = window.speechSynthesis.getVoices ? window.speechSynthesis.getVoices() : [];
    const btn = el("button", "secondary-btn", t("readAloud"));
    btn.type = "button";
    btn.style.marginTop = "8px";
    btn.addEventListener("click", () => {
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(speechText);
      const targetPrefix = currentLang === "ur" ? "ur" : (currentLang === "ps" ? "ps" : "en");
      const matched = voices.find((v) => (v.lang || "").toLowerCase().startsWith(targetPrefix));
      if (matched) u.voice = matched;
      u.lang = matched ? matched.lang : "en-US";
      window.speechSynthesis.speak(u);
    });
    container.appendChild(btn);
  }

  function renderAdvisoryCard(container, adv) {
    if (!adv) return;
    const box = el("div", "card");
    if (adv.status !== "grounded") {
      box.className = "status-card status-card--warning";
      box.appendChild(el("h3", null, adv.disease || "Information Unavailable"));
      box.appendChild(el("p", null, adv.uncertainty_limitations || adv.refusal_reason || ""));
      if (adv.safety_notice) {
        box.appendChild(el("p", "muted", adv.safety_notice));
      }
      container.appendChild(box);
      return;
    }

    // Verification & language transparency badges
    const badgeRow = el("div");
    const verBadge = adv.verification_status === "needs_official_source_verification"
      ? el("span", "badge badge--unverified", t("unverifiedBadge"))
      : el("span", "badge badge--verified", t("verifiedBadge"));
    badgeRow.appendChild(verBadge);

    if (adv.advisory_language !== adv.requested_language) {
      badgeRow.appendChild(el("span", "badge badge--info", adv.advisory_language_note));
    }
    if (adv.agro_zone_applied && adv.agro_zone_applied !== "all_kp") {
      badgeRow.appendChild(el("span", "badge badge--info", `Zone: ${adv.agro_zone_applied}`));
    }
    box.appendChild(badgeRow);

    box.appendChild(el("h3", null, adv.disease));
    if (adv.likely_cause) {
      box.appendChild(el("p", "muted", adv.likely_cause));
    }

    const ipmBanner = el("div", "status-card status-card--warning");
    ipmBanner.textContent = adv.safety_notice;
    box.appendChild(ipmBanner);

    if (adv.key_symptoms && adv.key_symptoms.length) {
      box.appendChild(el("h4", null, t("symptomsTitle")));
      const ul = el("ul");
      adv.key_symptoms.forEach((s) => ul.appendChild(el("li", null, s)));
      box.appendChild(ul);
    }

    if (adv.recommended_management && adv.recommended_management.length) {
      box.appendChild(el("h4", null, t("managementTitle")));
      const ul = el("ul");
      adv.recommended_management.forEach((m) => ul.appendChild(el("li", null, m)));
      box.appendChild(ul);
    }

    if (adv.prevention && adv.prevention.length) {
      box.appendChild(el("h4", null, t("preventionTitle")));
      const ul = el("ul");
      adv.prevention.forEach((p) => ul.appendChild(el("li", null, p)));
      box.appendChild(ul);
    }

    if (adv.source_citations && adv.source_citations.length) {
      box.appendChild(el("h4", null, t("citationsTitle")));
      const ul = el("ul");
      adv.source_citations.forEach((c) => ul.appendChild(el("li", "muted", c)));
      box.appendChild(ul);
    }

    addSpeechButton(box, `${adv.disease}. ${(adv.recommended_management || []).join(" ")} ${adv.safety_notice}`);
    container.appendChild(box);
  }

  function renderScanResult(data) {
    const out = document.getElementById("scanResultBox");
    out.textContent = "";

    if (data.status === "quality_failed") {
      const card = el("div", "status-card status-card--warning");
      card.appendChild(el("h3", null, t("retakeTitle")));
      card.appendChild(el("p", null, data.quality_gate.message));
      const ul = el("ul");
      (data.quality_gate.retake_tips || []).forEach((tip) => ul.appendChild(el("li", null, tip)));
      card.appendChild(ul);
      out.appendChild(card);
      return;
    }

    if (data.status === "vision_not_supported_for_crop") {
      const card = el("div", "status-card status-card--warning");
      const banner = (data.crop_triage && data.crop_triage.banner) || data.ood_assessment.decision_label;
      card.appendChild(el("h3", null, banner));
      if (data.crop_triage && data.crop_triage.extension_referral) {
        card.appendChild(el("p", null, data.crop_triage.extension_referral));
      }
      card.appendChild(el("p", "muted", data.ipm_safety_notice));
      out.appendChild(card);
      renderAdvisoryCard(out, data.advisory);
      return;
    }

    if (data.status === "information_unavailable") {
      const card = el("div", "status-card status-card--warning");
      const banner = (data.crop_triage && data.crop_triage.banner) || t("oodTitle");
      card.appendChild(el("h3", null, banner));
      if (data.crop_triage && data.crop_triage.extension_referral) {
        card.appendChild(el("p", null, data.crop_triage.extension_referral));
      }
      card.appendChild(el("p", "muted", data.ipm_safety_notice));
      out.appendChild(card);
      return;
    }

    if (data.status === "crop_mismatch_abstention") {
      const card = el("div", "status-card status-card--warning");
      const banner = (data.crop_triage && data.crop_triage.banner) || t("oodTitle");
      card.appendChild(el("h3", null, banner));
      if (data.crop_triage && data.crop_triage.guidance) {
        card.appendChild(el("p", null, data.crop_triage.guidance));
      }
      card.appendChild(el("p", "muted", data.ipm_safety_notice));
      out.appendChild(card);
      return;
    }

    if (data.status === "uncertain_or_ood") {
      const card = el("div", "status-card status-card--warning");
      card.appendChild(el("h3", null, data.ood_assessment.decision_label || t("oodTitle")));
      card.appendChild(el("p", null, data.ood_assessment.explanation));
      card.appendChild(el("p", "muted", data.ipm_safety_notice));
      out.appendChild(card);
      return;
    }

    // Diagnosed leaf card color: Critical red for Late Blight escalation, Green for Healthy, Amber otherwise
    const hasCritical = (data.safety_alerts || []).some((a) => a.severity === "critical");
    const isHealthy = data.prediction && String(data.prediction.predicted_class || "").endsWith("___healthy");
    const statusClass = hasCritical
      ? "status-card status-card--critical"
      : (isHealthy ? "status-card status-card--healthy" : "status-card status-card--warning");

    const hero = el("div", statusClass);
    const titleTxt = data.advisory && data.advisory.disease
      ? data.advisory.disease
      : (data.prediction ? data.prediction.predicted_class : "");
    hero.appendChild(el("h2", null, titleTxt));
    if (isHealthy) {
      hero.appendChild(el("span", "badge badge--verified", t("healthyBadge")));
    }

    (data.safety_alerts || []).forEach((alert) => {
      const aBox = el("div", "card");
      aBox.appendChild(el("strong", null, alert.title));
      aBox.appendChild(el("p", null, alert.message));
      hero.appendChild(aBox);
    });

    if (data.differential_diagnosis) {
      const dBox = el("div", "card");
      dBox.appendChild(el("strong", null, data.differential_diagnosis.headline));
      const ul = el("ul");
      (data.differential_diagnosis.questions || []).forEach((q) => ul.appendChild(el("li", null, q)));
      dBox.appendChild(ul);
      hero.appendChild(dBox);
    }

    out.appendChild(hero);
    renderAdvisoryCard(out, data.advisory);

    // Collapsible Officer / Grad-CAM Technical Drawer
    const details = el("details");
    details.appendChild(el("summary", null, t("officerTitle")));
    if (data.prediction) {
      details.appendChild(
        el("p", "muted", `Model Label: ${data.prediction.predicted_class} | Confidence: ${(data.prediction.confidence * 100).toFixed(1)}%`)
      );
      if (data.prediction.top2_predictions) {
        const top2Str = data.prediction.top2_predictions
          .map((p) => `${p.class_name}: ${(p.confidence * 100).toFixed(1)}%`)
          .join(" | ");
        details.appendChild(el("p", "muted", `Top-2: ${top2Str}`));
      }
    }
    if (data.ood_assessment) {
      details.appendChild(
        el("p", "muted", `OOD Metrics — CosDist: ${data.ood_assessment.min_centroid_distance ?? "N/A"}, Energy: ${data.ood_assessment.energy_score}`)
      );
    }
    if (data.gradcam_overlay_base64) {
      const img = el("img", "preview-img");
      img.src = `data:image/jpeg;base64,${data.gradcam_overlay_base64}`;
      img.alt = "Grad-CAM Overlay";
      details.appendChild(img);
    }
    out.appendChild(details);
  }

  async function loadCapabilities() {
    try {
      const res = await fetch("/v1/capabilities");
      if (!res.ok) return;
      const cap = await res.json();
      const zoneSel = document.getElementById("agroZoneSelect");
      zoneSel.textContent = "";
      cap.kp_agro_zones.forEach((z) => {
        const opt = el("option", null, currentLang === "en" ? z.label_en : z.label_ur);
        opt.value = z.id;
        zoneSel.appendChild(opt);
      });

      const notice = document.getElementById("capabilityNotice");
      const visionStr = cap.vision_and_knowledge_crops.join(", ");
      const kbStr = cap.knowledge_only_ingested_crops.length
        ? cap.knowledge_only_ingested_crops.join(", ")
        : "None ingested yet";
      notice.textContent = `Camera + Advisory: ${visionStr} | Knowledge-Only (Ingested): ${kbStr}`;
    } catch (_) {
      // Offline fallback silently leaves default select
    }
  }

  async function refreshFieldsUI() {
    const activeInfo = document.getElementById("activeFarmerInfo");
    const scanSel = document.getElementById("scanFieldSelect");
    const journalSel = document.getElementById("journalFieldSelect");
    scanSel.textContent = "";
    journalSel.textContent = "";
    scanSel.appendChild(el("option", null, "-- No Field Selected --")).value = "";

    if (!activeFarmerId) {
      activeInfo.textContent = "No farmer profile selected yet.";
      return;
    }
    try {
      const res = await fetch(`/v1/fields/${encodeURIComponent(activeFarmerId)}`);
      if (!res.ok) {
        activeInfo.textContent = "Farmer profile not found on server.";
        return;
      }
      const data = await res.json();
      activeInfo.textContent = `Active Farmer: ${data.farmer.display_name} (${data.farmer.farmer_id})`;
      cachedFields = data.fields || [];
      cachedFields.forEach((f) => {
        const label = `${f.field_name} (${f.crop})`;
        const opt1 = el("option", null, label);
        opt1.value = f.field_id;
        scanSel.appendChild(opt1);
        const opt2 = el("option", null, label);
        opt2.value = f.field_id;
        journalSel.appendChild(opt2);
      });
      if (cachedFields.length > 0) {
        await loadTimeline(cachedFields[0].field_id);
      }
    } catch (_) {
      activeInfo.textContent = "Could not load farmer fields.";
    }
  }

  async function loadTimeline(fieldId) {
    const listBox = document.getElementById("timelineList");
    listBox.textContent = "";
    if (!fieldId) return;
    const res = await fetch(`/v1/fields/${encodeURIComponent(fieldId)}/timeline`);
    if (!res.ok) return;
    const data = await res.json();
    if (!data.timeline || data.timeline.length === 0) {
      listBox.appendChild(el("p", "muted", "No scans or treatment logs recorded yet."));
      return;
    }
    data.timeline.forEach((entry) => {
      const row = el("div", "timeline-item");
      const rec = entry.record;
      if (entry.entry_type === "scan") {
        const clsTxt = rec.ood_flagged
          ? "Uncertain/OOD"
          : (rec.quality_pass ? (rec.predicted_class || "Unknown") : "Quality Retake");
        row.appendChild(el("strong", null, `📷 Scan: ${clsTxt}`));
        row.appendChild(el("div", "muted", `${entry.event_time} | Status: ${rec.verification_status}`));
        if (rec.farmer_notes) row.appendChild(el("div", null, rec.farmer_notes));
      } else {
        row.appendChild(el("strong", null, `📝 Action: ${rec.action_type}`));
        row.appendChild(el("div", "muted", `${entry.event_time}${rec.next_reminder_date ? ` | Re-check: ${rec.next_reminder_date}` : ""}`));
        row.appendChild(el("div", null, rec.notes));
      }
      listBox.appendChild(row);
    });
  }

  function updateScanButtonState() {
    const cropVal = document.getElementById("scanCropSelect").value;
    document.getElementById("runScanBtn").disabled = !(compressedBlob && cropVal);
  }

  async function renderOfflineEmergencyCards() {
    const box = document.getElementById("offlineCardsBanner");
    if (!box) return;
    if (navigator.onLine) {
      box.classList.add("hidden");
      box.textContent = "";
      return;
    }
    try {
      const res = await fetch("/offline_emergency_cards.json");
      if (!res.ok) return;
      const payload = await res.json();
      box.textContent = "";
      box.className = "status-card status-card--warning";
      box.appendChild(el("h3", null, "Offline Safety Cards (Zero Village Signal Mode)"));
      (payload.cards || []).forEach((c) => {
        const sub = el("div", "card");
        const title = currentLang === "ps" ? c.title_ps : (currentLang === "ur" ? c.title_ur : c.title_en);
        const steps = currentLang === "ps" ? c.steps_ps : (currentLang === "ur" ? c.steps_ur : c.steps_en);
        sub.appendChild(el("strong", null, title));
        const ul = el("ul");
        (steps || []).forEach((s) => ul.appendChild(el("li", null, s)));
        sub.appendChild(ul);
        box.appendChild(sub);
      });
    } catch (_) {
      // Cache unavailable
    }
  }

  function initEvents() {
    document.querySelectorAll(".chip-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        applyLanguage(btn.dataset.lang);
        renderOfflineEmergencyCards();
      });
    });

    document.getElementById("scanCropSelect").addEventListener("change", updateScanButtonState);

    window.addEventListener("online", renderOfflineEmergencyCards);
    window.addEventListener("offline", renderOfflineEmergencyCards);

    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
        ["scan", "ask", "journal"].forEach((tab) => {
          document.getElementById(`panel-${tab}`).classList.toggle("hidden", tab !== target);
        });
      });
    });

    document.getElementById("leafInput").addEventListener("change", async (e) => {
      const file = e.target.files && e.target.files[0];
      const info = document.getElementById("compressionInfo");
      const prev = document.getElementById("leafPreview");
      const btn = document.getElementById("runScanBtn");
      if (!file) {
        compressedBlob = null;
        btn.disabled = true;
        return;
      }
      compressedBlob = await compressImageForRuralUpload(file);
      const origKB = Math.round(file.size / 1024);
      const compKB = Math.round(compressedBlob.size / 1024);
      info.textContent = `3G Ready: Compressed ${origKB} KB -> ${compKB} KB JPEG`;
      info.classList.remove("hidden");
      prev.src = URL.createObjectURL(compressedBlob);
      prev.classList.remove("hidden");
      updateScanButtonState();
    });

    document.getElementById("runScanBtn").addEventListener("click", async () => {
      const scanCrop = document.getElementById("scanCropSelect").value;
      if (!compressedBlob || !scanCrop) return;
      const btn = document.getElementById("runScanBtn");
      btn.disabled = true;
      btn.textContent = t("analyzing");
      try {
        const fd = new FormData();
        fd.append("file", compressedBlob, "leaf_compressed.jpg");
        fd.append("selected_crop", scanCrop);
        fd.append("kp_agro_zone", document.getElementById("agroZoneSelect").value);
        fd.append("language", currentLang);
        const fieldId = document.getElementById("scanFieldSelect").value;
        if (fieldId) fd.append("field_id", fieldId);
        const notes = document.getElementById("scanNotes").value.trim();
        if (notes) fd.append("farmer_notes", notes);
        fd.append("include_gradcam", document.getElementById("gradcamToggle").checked ? "true" : "false");

        const res = await fetch("/v1/diagnose", { method: "POST", body: fd });
        const data = await res.json();
        if (!res.ok) {
          const out = document.getElementById("scanResultBox");
          out.textContent = "";
          const errCard = el("div", "status-card status-card--warning", JSON.stringify(data.detail || data));
          out.appendChild(errCard);
        } else {
          renderScanResult(data);
        }
      } finally {
        updateScanButtonState();
        btn.textContent = t("runScanBtn");
      }
    });

    document.getElementById("runAskBtn").addEventListener("click", async () => {
      const q = document.getElementById("askQuery").value.trim();
      if (!q) return;
      const btn = document.getElementById("runAskBtn");
      btn.disabled = true;
      btn.textContent = t("loadingAsk");
      const box = document.getElementById("askResultBox");
      box.textContent = "";
      try {
        const body = {
          query: q,
          crop: document.getElementById("askCropSelect").value || null,
          kp_agro_zone: document.getElementById("agroZoneSelect").value || null,
          topic: document.getElementById("askTopicSelect").value || null,
          language: currentLang,
        };
        const res = await fetch("/v1/advise", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        const data = await res.json();
        renderAdvisoryCard(box, data);
      } finally {
        btn.disabled = false;
        btn.textContent = t("runAskBtn");
      }
    });

    document.getElementById("createFarmerBtn").addEventListener("click", async () => {
      const name = document.getElementById("farmerNameInput").value.trim();
      if (!name) return;
      const res = await fetch("/v1/farmers", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          display_name: name,
          preferred_language: currentLang,
          kp_agro_zone: document.getElementById("agroZoneSelect").value || "all_kp",
        }),
      });
      if (res.ok) {
        const farmer = await res.json();
        activeFarmerId = farmer.farmer_id;
        localStorage.setItem("kp_farmer_id", activeFarmerId);
        await refreshFieldsUI();
      }
    });

    document.getElementById("createFieldBtn").addEventListener("click", async () => {
      if (!activeFarmerId) return;
      const fname = document.getElementById("fieldNameInput").value.trim();
      if (!fname) return;
      const areaVal = document.getElementById("fieldAreaInput").value;
      const res = await fetch("/v1/fields", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          farmer_id: activeFarmerId,
          field_name: fname,
          crop: document.getElementById("fieldCropSelect").value,
          area_kanal: areaVal ? Number(areaVal) : null,
        }),
      });
      if (res.ok) {
        document.getElementById("fieldNameInput").value = "";
        await refreshFieldsUI();
      }
    });

    document.getElementById("refreshTimelineBtn").addEventListener("click", async () => {
      const fid = document.getElementById("journalFieldSelect").value;
      if (fid) await loadTimeline(fid);
    });

    document.getElementById("logTreatmentBtn").addEventListener("click", async () => {
      const fid = document.getElementById("journalFieldSelect").value;
      const notes = document.getElementById("trtNotesInput").value.trim();
      if (!fid || !notes) return;
      const rem = document.getElementById("trtReminderInput").value || null;
      const res = await fetch("/v1/treatments", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          field_id: fid,
          action_type: document.getElementById("trtActionSelect").value,
          notes,
          next_reminder_date: rem,
        }),
      });
      if (res.ok) {
        document.getElementById("trtNotesInput").value = "";
        await loadTimeline(fid);
      }
    });
  }

  document.addEventListener("DOMContentLoaded", async () => {
    if ("serviceWorker" in navigator) {
      navigator.serviceWorker.register("/sw.js").catch(() => {});
    }
    applyLanguage("en");
    initEvents();
    await renderOfflineEmergencyCards();
    await loadCapabilities();
    await refreshFieldsUI();
  });
})();
