(() => {
  const ALLOWED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"];
  const MAX_FILE_BYTES = 10 * 1024 * 1024;

  const dropZone = document.getElementById("dropZone");
  const imageInput = document.getElementById("imageInput");
  const browseBtn = document.getElementById("browseBtn");
  const changeBtn = document.getElementById("changeBtn");
  const removeBtn = document.getElementById("removeBtn");
  const detectBtn = document.getElementById("detectBtn");
  const detectBtnText = document.getElementById("detectBtnText");
  const detectSpinner = document.getElementById("detectSpinner");
  const resetBtn = document.getElementById("resetBtn");

  const uploadPlaceholder = document.getElementById("uploadPlaceholder");
  const previewContainer = document.getElementById("previewContainer");
  const previewImage = document.getElementById("previewImage");
  const fileNameEl = document.getElementById("fileName");
  const fileSizeEl = document.getElementById("fileSize");
  const detectError = document.getElementById("detectError");
  const detectErrorText = document.getElementById("detectErrorText");

  const resultStatusPill = document.getElementById("resultStatusPill");
  const resultEmpty = document.getElementById("resultEmpty");
  const resultContent = document.getElementById("resultContent");
  const resultBanner = document.getElementById("resultBanner");
  const resultThumb = document.getElementById("resultThumb");
  const resultLabel = document.getElementById("resultLabel");
  const resultBadge = document.getElementById("resultBadge");
  const resultDescription = document.getElementById("resultDescription");
  const confidenceSection = document.getElementById("confidenceSection");
  const confidenceValue = document.getElementById("confidenceValue");
  const probabilityBars = document.getElementById("probabilityBars");
  const metaDimensions = document.getElementById("metaDimensions");
  const metaFeatures = document.getElementById("metaFeatures");

  let selectedFile = null;
  let previewDataUrl = "";
  let isPredicting = false;
  let metricsChartInstance = null;

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function formatPct(value) {
    return `${(value * 100).toFixed(2)}%`;
  }

  function showError(message) {
    detectErrorText.textContent = message;
    detectError.classList.remove("d-none");
  }

  function clearError() {
    detectErrorText.textContent = "";
    detectError.classList.add("d-none");
  }

  function validateFile(file) {
    if (!file) return "Tidak ada file yang dipilih.";
    const lowerName = file.name.toLowerCase();
    const hasAllowedExt = ALLOWED_EXTENSIONS.some((ext) => lowerName.endsWith(ext));
    if (!hasAllowedExt) {
      return "Format file tidak didukung. Gunakan JPG, JPEG, PNG, atau WEBP.";
    }
    if (file.size === 0) {
      return "File gambar kosong.";
    }
    if (file.size > MAX_FILE_BYTES) {
      return "Ukuran file melebihi batas maksimal 10 MB.";
    }
    return null;
  }

  function setSelectedFile(file) {
    clearError();
    const validationError = validateFile(file);
    if (validationError) {
      showError(validationError);
      return;
    }

    selectedFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
      previewDataUrl = e.target.result;
      previewImage.src = previewDataUrl;
      fileNameEl.textContent = file.name;
      fileSizeEl.textContent = formatBytes(file.size);
      uploadPlaceholder.classList.add("d-none");
      previewContainer.classList.remove("d-none");
      dropZone.classList.add("has-file");
      detectBtn.disabled = false;
    };
    reader.onerror = () => {
      showError("Gagal membaca file gambar untuk preview.");
    };
    reader.readAsDataURL(file);
  }

  function resetSelection(clearResult = false) {
    selectedFile = null;
    previewDataUrl = "";
    imageInput.value = "";
    previewImage.src = "";
    uploadPlaceholder.classList.remove("d-none");
    previewContainer.classList.add("d-none");
    dropZone.classList.remove("has-file");
    detectBtn.disabled = true;
    clearError();

    if (clearResult) {
      resultContent.classList.add("d-none");
      resultContent.classList.remove("d-flex");
      resultEmpty.classList.remove("d-none");
      resultStatusPill.textContent = "Menunggu Input";
      resultStatusPill.className = "status-pill status-idle";
    }
  }

  function setLoading(loading) {
    isPredicting = loading;
    detectBtn.disabled = loading || !selectedFile;
    changeBtn.disabled = loading;
    removeBtn.disabled = loading;
    if (loading) {
      detectBtnText.classList.add("d-none");
      detectSpinner.classList.remove("d-none");
    } else {
      detectBtnText.classList.remove("d-none");
      detectSpinner.classList.add("d-none");
    }
  }

  function getCategoryColor(label) {
    if (label === "Mentah") return "#2E7D32";
    if (label === "Setengah Matang") return "#F4C542";
    if (label === "Matang") return "#E67E22";
    return "#6B7280";
  }

  function renderPredictionResult(result) {
    resultEmpty.classList.add("d-none");
    resultContent.classList.remove("d-none");
    resultContent.classList.add("d-flex");

    resultStatusPill.textContent = "Selesai";
    resultStatusPill.className = "status-pill status-done";

    resultThumb.src = previewDataUrl;
    resultLabel.textContent = result.display_label;
    resultDescription.textContent = result.description;

    resultBanner.className = `result-banner cat-${result.color_key}`;
    resultBadge.style.backgroundColor = result.badge_color;

    metaDimensions.textContent = `${result.image_dimensions.width} × ${result.image_dimensions.height} px`;
    metaFeatures.textContent = `${result.feature_dimension} fitur (${result.feature_set})`;

    if (result.supports_confidence && result.probabilities) {
      confidenceSection.classList.remove("d-none");
      confidenceValue.textContent = formatPct(result.confidence);
      probabilityBars.innerHTML = "";

      Object.entries(result.probabilities).forEach(([cls, prob]) => {
        const row = document.createElement("div");
        const pct = (prob * 100).toFixed(1);
        const barColor = getCategoryColor(cls);
        row.innerHTML = `
          <div class="d-flex justify-content-between small mb-1">
            <span class="fw-medium text-dark">${cls}</span>
            <span class="text-secondary fw-semibold">${pct}%</span>
          </div>
          <div class="prob-bar-track">
            <div class="prob-bar-fill" style="width: ${pct}%; background-color: ${barColor};"></div>
          </div>
        `;
        probabilityBars.appendChild(row);
      });
    } else {
      confidenceSection.classList.add("d-none");
      probabilityBars.innerHTML = "";
    }
  }

  async function runPrediction() {
    if (!selectedFile || isPredicting) return;
    clearError();
    setLoading(true);

    const formData = new FormData();
    formData.append("image", selectedFile);

    try {
      const response = await fetch("/predict", {
        method: "POST",
        body: formData,
      });
      const payload = await response.json();

      if (!response.ok || !payload.success) {
        throw new Error(payload.error || "Gagal memproses klasifikasi gambar.");
      }
      renderPredictionResult(payload.result);
    } catch (err) {
      showError(err.message || "Terjadi kesalahan koneksi ke server.");
    } finally {
      setLoading(false);
    }
  }

  // Upload & Drag/Drop Event Listeners
  browseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    imageInput.click();
  });

  changeBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    imageInput.click();
  });

  removeBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    resetSelection(false);
  });

  resetBtn.addEventListener("click", () => {
    resetSelection(true);
    dropZone.scrollIntoView({ behavior: "smooth", block: "center" });
  });

  dropZone.addEventListener("click", () => {
    if (!selectedFile) {
      imageInput.click();
    }
  });

  dropZone.addEventListener("keydown", (e) => {
    if ((e.key === "Enter" || e.key === " ") && !selectedFile) {
      e.preventDefault();
      imageInput.click();
    }
  });

  imageInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      setSelectedFile(e.target.files[0]);
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropZone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropZone.classList.remove("drag-over");
    });
  });

  dropZone.addEventListener("drop", (e) => {
    const files = e.dataTransfer?.files;
    if (files && files[0]) {
      setSelectedFile(files[0]);
    }
  });

  detectBtn.addEventListener("click", runPrediction);

  // Evaluation Section Rendering
  function renderConfusionMatrix(cmData) {
    const wrapper = document.getElementById("confusionMatrixWrapper");
    const labels = cmData.labels;
    const matrix = cmData.matrix;
    const maxVal = Math.max(...matrix.flat(), 1);

    let tableHtml = `<div class="cm-grid-layout">
      <div class="cm-y-axis-title">Aktual</div>
      <div>
        <table class="cm-table">
          <thead>
            <tr>
              <th></th>
              ${labels.map((l) => `<th>${l}</th>`).join("")}
            </tr>
          </thead>
          <tbody>`;

    matrix.forEach((row, rIdx) => {
      const rowSum = row.reduce((acc, v) => acc + v, 0) || 1;
      tableHtml += `<tr><th class="cm-row-header">${labels[rIdx]}</th>`;
      row.forEach((val, cIdx) => {
        const intensity = val / maxVal;
        const alpha = 0.1 + intensity * 0.78;
        const textColor = intensity > 0.52 ? "#FFFFFF" : "#1B4332";
        const pct = ((val / rowSum) * 100).toFixed(1);
        const borderStyle = rIdx === cIdx ? "border: 2px solid #1B4332;" : "border: 1px solid #d8e6da;";
        tableHtml += `
          <td>
            <div class="cm-cell" style="background-color: rgba(46, 125, 50, ${alpha.toFixed(2)}); color: ${textColor}; ${borderStyle}"
                 title="Aktual: ${labels[rIdx]} | Prediksi: ${labels[cIdx]} | Jumlah: ${val} (${pct}%)">
              <div class="cm-cell-count">${val}</div>
              <div class="cm-cell-pct">${pct}%</div>
            </div>
          </td>`;
      });
      tableHtml += `</tr>`;
    });

    tableHtml += `</tbody></table>
        <div class="cm-x-axis-title">Prediksi</div>
      </div>
    </div>`;
    wrapper.innerHTML = tableHtml;
  }

  function renderMetricsChart(reportRows) {
    const ctx = document.getElementById("metricsChart");
    if (!ctx || typeof Chart === "undefined") return;

    if (metricsChartInstance) {
      metricsChartInstance.destroy();
    }

    metricsChartInstance = new Chart(ctx, {
      type: "bar",
      data: {
        labels: reportRows.map((r) => r.class),
        datasets: [
          {
            label: "Precision",
            data: reportRows.map((r) => Number((r.precision * 100).toFixed(2))),
            backgroundColor: "#2E7D32",
            borderRadius: 6,
          },
          {
            label: "Recall",
            data: reportRows.map((r) => Number((r.recall * 100).toFixed(2))),
            backgroundColor: "#F4C542",
            borderRadius: 6,
          },
          {
            label: "F1-Score",
            data: reportRows.map((r) => Number((r.f1_score * 100).toFixed(2))),
            backgroundColor: "#E67E22",
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: {
            beginAtZero: true,
            max: 100,
            ticks: {
              callback: (value) => `${value}%`,
            },
            grid: {
              color: "rgba(0,0,0,0.05)",
            },
          },
          x: {
            grid: {
              display: false,
            },
          },
        },
        plugins: {
          legend: {
            position: "bottom",
          },
          tooltip: {
            callbacks: {
              label: (context) => `${context.dataset.label}: ${context.parsed.y}%`,
            },
          },
        },
      },
    });
  }

  function renderReportTable(reportRows, averages) {
    const tbody = document.getElementById("classificationReportBody");
    tbody.innerHTML = "";

    reportRows.forEach((row) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td class="fw-semibold text-dark">${row.class}</td>
        <td class="text-end">${formatPct(row.precision)}</td>
        <td class="text-end">${formatPct(row.recall)}</td>
        <td class="text-end">${formatPct(row.f1_score)}</td>
        <td class="text-end">${row.support}</td>
      `;
      tbody.appendChild(tr);
    });

    const summaryEntries = [
      ["Macro Avg", averages.macro_avg],
      ["Weighted Avg", averages.weighted_avg],
    ];
    summaryEntries.forEach(([label, avg]) => {
      const tr = document.createElement("tr");
      tr.className = "summary-row";
      tr.innerHTML = `
        <td>${label}</td>
        <td class="text-end">${formatPct(avg.precision)}</td>
        <td class="text-end">${formatPct(avg.recall)}</td>
        <td class="text-end">${formatPct(avg.f1_score)}</td>
        <td class="text-end">${avg.support}</td>
      `;
      tbody.appendChild(tr);
    });
  }

  function renderEvaluationInfo(data) {
    const dl = document.getElementById("evaluationInfoList");
    const s = data.summary_metrics;
    const cfg = data.model_config;
    const ds = data.dataset;

    const items = [
      ["Jumlah Data Pengujian", `${s.test_samples} gambar (dari ${ds.total_unique_images} unik)`],
      ["Prediksi Benar / Salah", `${s.correct_predictions} benar / ${s.incorrect_predictions} salah`],
      ["Ekstraksi Fitur", `${cfg.feature_extractor} (${cfg.feature_dimension} fitur)`],
      ["Algoritma Klasifikasi", `${cfg.scaler} + ${cfg.classifier}`],
      ["Konfigurasi KNN", `k = ${cfg.n_neighbors}, weights = ${cfg.weights}, ${cfg.metric}`],
      ["Preprocessing", `Resize ${cfg.image_resize.join("x")}, crop ${cfg.center_crop}`],
      ["Pembagian Dataset", ds.split_method],
    ];

    dl.innerHTML = items
      .map(
        ([term, val]) => `
        <div class="info-dl-item">
          <dt>${term}</dt>
          <dd>${val}</dd>
        </div>`
      )
      .join("");
  }

  async function loadEvaluation() {
    const evalContainer = document.getElementById("evalContainer");
    const evalUnavailable = document.getElementById("evalUnavailable");
    const evalUnavailableText = document.getElementById("evalUnavailableText");

    try {
      const res = await fetch("/evaluation");
      const payload = await res.json();
      if (!res.ok || !payload.available) {
        evalContainer.classList.add("d-none");
        evalUnavailable.classList.remove("d-none");
        evalUnavailableText.textContent = payload.message || "Data evaluasi belum tersedia.";
        return;
      }

      const data = payload.data;
      const sm = data.summary_metrics;

      document.getElementById("metricAccuracy").textContent = formatPct(sm.accuracy);
      document.getElementById("metricAccuracySub").textContent = `${sm.correct_predictions} dari ${sm.test_samples} tepat`;

      document.getElementById("metricPrecision").textContent = formatPct(sm.precision_macro);
      document.getElementById("metricPrecisionSub").textContent = `Macro Avg • Weighted: ${formatPct(sm.precision_weighted)}`;

      document.getElementById("metricRecall").textContent = formatPct(sm.recall_macro);
      document.getElementById("metricRecallSub").textContent = `Macro Avg • Weighted: ${formatPct(sm.recall_weighted)}`;

      document.getElementById("metricF1").textContent = formatPct(sm.f1_macro);
      document.getElementById("metricF1Sub").textContent = `Macro Avg • Weighted: ${formatPct(sm.f1_weighted)}`;

      renderConfusionMatrix(data.confusion_matrix);
      renderMetricsChart(data.classification_report);
      renderReportTable(data.classification_report, data.averages);
      renderEvaluationInfo(data);
    } catch (_err) {
      evalContainer.classList.add("d-none");
      evalUnavailable.classList.remove("d-none");
      evalUnavailableText.textContent = "Gagal memuat data evaluasi model dari server.";
    }
  }

  // Highlight active nav link on scroll
  const navLinks = document.querySelectorAll(".palm-navbar .nav-link");
  const sections = ["beranda", "deteksi", "evaluasi", "tentang"].map((id) =>
    document.getElementById(id)
  );

  window.addEventListener("scroll", () => {
    const scrollPos = window.scrollY + 120;
    let activeId = "beranda";
    sections.forEach((sec) => {
      if (sec && sec.offsetTop <= scrollPos) {
        activeId = sec.id;
      }
    });
    navLinks.forEach((link) => {
      link.classList.toggle("active", link.getAttribute("href") === `#${activeId}`);
    });
  });

  loadEvaluation();
})();
