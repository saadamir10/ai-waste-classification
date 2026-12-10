/*
 * Waste Classifier - upload page behaviour.
 *
 * Lets the user choose, drop or photograph an image, shows a preview, sends
 * the image to POST /api/predict and displays the JSON result: the predicted
 * class, its confidence, a bar for every class and a disposal tip. If the
 * "Show what the model looked at" box is ticked, it also asks for a Grad-CAM
 * heat map (explain=1) and shows it beside the photo.
 */
(function () {
  "use strict";

  const form = document.getElementById("upload-form");
  if (!form) {
    return; // Only the home page has an upload form.
  }

  // Limits are passed from the server through data attributes on the form,
  // so the browser and the Flask app always agree.
  const maxBytes = Number(form.dataset.maxBytes);
  const maxMegabytes = form.dataset.maxMb;
  const allowedExtensions = form.dataset.allowedExtensions.split(",");

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const cameraInput = document.getElementById("camera-input");
  const preview = document.getElementById("preview");
  const previewImage = document.getElementById("preview-image");
  const previewCaption = document.getElementById("preview-caption");
  const formError = document.getElementById("form-error");
  const classifyButton = document.getElementById("classify-button");

  const resultCard = document.getElementById("result-card");
  const resultPlaceholder = document.getElementById("result-placeholder");
  const resultContent = document.getElementById("result-content");
  const resultClass = document.getElementById("result-class");
  const resultConfidence = document.getElementById("result-confidence");
  const lowConfidence = document.getElementById("low-confidence");
  const resultTip = document.getElementById("result-tip");
  const probabilityList = document.getElementById("probability-list");
  const resultTime = document.getElementById("result-time");
  const statusMessage = document.getElementById("status-message");
  const explainToggle = document.getElementById("explain-toggle");
  const explanation = document.getElementById("explanation");
  const explanationPhoto = document.getElementById("explanation-photo");
  const explanationHeatmap = document.getElementById("explanation-heatmap");
  const explanationUnavailable = document.getElementById("explanation-unavailable");

  let selectedFile = null;
  let previewUrl = null;

  /* ---------- Small helpers ---------- */

  function capitalise(text) {
    return text.charAt(0).toUpperCase() + text.slice(1);
  }

  function formatPercent(probability) {
    return (probability * 100).toFixed(1) + "%";
  }

  function formatFileSize(bytes) {
    if (bytes < 1024 * 1024) {
      return Math.max(1, Math.round(bytes / 1024)) + " KB";
    }
    return (bytes / (1024 * 1024)).toFixed(1) + " MB";
  }

  function fileExtension(name) {
    return name.includes(".") ? name.split(".").pop().toLowerCase() : "";
  }

  function showError(message) {
    formError.textContent = message;
    formError.hidden = false;
  }

  function clearError() {
    formError.textContent = "";
    formError.hidden = true;
  }

  /* ---------- Choosing an image ---------- */

  function clearExplanation() {
    explanation.hidden = true;
    explanationUnavailable.hidden = true;
    explanationHeatmap.removeAttribute("src");
    explanationPhoto.removeAttribute("src");
  }

  function clearResult() {
    clearExplanation();
    resultContent.hidden = true;
    resultPlaceholder.hidden = false;
    statusMessage.textContent = "";
  }

  // Checks the file in the browser first (the server checks again) so the
  // user gets instant feedback, then shows a preview of it.
  function selectFile(file) {
    if (!file) {
      return;
    }
    clearError();
    clearResult();

    if (!allowedExtensions.includes(fileExtension(file.name))) {
      showError("Unsupported file type. Please choose a " +
        allowedExtensions.map((ext) => ext.toUpperCase()).join(", ") + " image.");
      return;
    }
    if (file.size > maxBytes) {
      showError("This file is " + formatFileSize(file.size) +
        ". Please choose an image smaller than " + maxMegabytes + " MB.");
      return;
    }

    selectedFile = file;
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl); // free the memory used by the old preview
    }
    previewUrl = URL.createObjectURL(file);
    previewImage.src = previewUrl;
    previewImage.alt = "Preview of the selected photo, " + file.name;
    previewCaption.textContent = file.name + " (" + formatFileSize(file.size) + ")";
    preview.hidden = false;
    dropzone.classList.add("has-file");
    classifyButton.disabled = false;
  }

  function handleInputChange(event) {
    selectFile(event.target.files[0]);
    // Clearing the input means choosing the same file again still triggers "change".
    event.target.value = "";
  }

  fileInput.addEventListener("change", handleInputChange);
  cameraInput.addEventListener("change", handleInputChange);

  /* ---------- Drag and drop ---------- */

  ["dragenter", "dragover"].forEach((type) => {
    dropzone.addEventListener(type, (event) => {
      event.preventDefault();
      dropzone.classList.add("is-dragover");
    });
  });

  ["dragleave", "drop"].forEach((type) => {
    dropzone.addEventListener(type, () => {
      dropzone.classList.remove("is-dragover");
    });
  });

  dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    selectFile(event.dataTransfer.files[0]);
  });

  // Stops the browser opening the image (and leaving the page) if it is
  // dropped just outside the drop zone.
  window.addEventListener("dragover", (event) => event.preventDefault());
  window.addEventListener("drop", (event) => event.preventDefault());

  /* ---------- Classifying ---------- */

  function setLoading(isLoading) {
    classifyButton.disabled = isLoading;
    classifyButton.classList.toggle("is-loading", isLoading);
    classifyButton.textContent = isLoading ? "Classifying…" : "Classify";
    resultCard.setAttribute("aria-busy", String(isLoading));
    if (isLoading) {
      statusMessage.textContent = "Classifying the photo, please wait.";
    }
  }

  // Builds one row per class (highest probability first): name, bar, percentage.
  function renderProbabilities(probabilities, predictedClass) {
    const rows = Object.entries(probabilities).sort((a, b) => b[1] - a[1]);
    probabilityList.replaceChildren();

    rows.forEach(([name, probability]) => {
      const item = document.createElement("li");
      item.className = "probability-item";
      if (name === predictedClass) {
        item.classList.add("is-predicted");
      }

      const label = document.createElement("span");
      label.className = "probability-name";
      label.textContent = capitalise(name);

      // The bar is decorative; the percentage next to it carries the information.
      const track = document.createElement("span");
      track.className = "probability-track";
      track.setAttribute("aria-hidden", "true");
      const fill = document.createElement("span");
      fill.className = "probability-fill";
      fill.style.width = (probability * 100).toFixed(1) + "%";
      track.appendChild(fill);

      const value = document.createElement("span");
      value.className = "probability-value";
      value.textContent = formatPercent(probability);

      item.append(label, track, value);
      probabilityList.appendChild(item);
    });
  }

  // Shows the Grad-CAM overlay (if one was asked for) next to the photo.
  function showExplanation(data, className, explainRequested) {
    clearExplanation();
    if (!explainRequested) {
      return;
    }
    if (!data.heatmap_png) {
      explanationUnavailable.hidden = false;
      return;
    }
    explanationPhoto.src = previewUrl;
    explanationPhoto.alt = "The photo that was classified";
    explanationHeatmap.src = data.heatmap_png;
    explanationHeatmap.alt = "Heat map over the photo: red areas influenced the prediction " +
      className + " the most, blue areas the least";
    explanation.hidden = false;
  }

  function showResult(data, explainRequested) {
    const className = capitalise(data.class);
    resultClass.textContent = className;
    resultConfidence.textContent = formatPercent(data.confidence);
    lowConfidence.hidden = !data.low_confidence;
    resultTip.textContent = data.tip;
    resultTime.textContent = Math.round(data.inference_ms) + " ms";
    renderProbabilities(data.probabilities, data.class);
    showExplanation(data, className, explainRequested);

    resultPlaceholder.hidden = true;
    resultContent.hidden = false;
    statusMessage.textContent = "Prediction: " + className + ", " +
      formatPercent(data.confidence) + " confidence." +
      (data.low_confidence ? " Low confidence, the model isn't sure." : "");
    // Moving focus to the answer helps keyboard and screen-reader users, and
    // scrolls it into view on phones where the result is below the form.
    resultClass.focus();
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!selectedFile) {
      showError("Please choose a photo first.");
      return;
    }
    clearError();

    const formData = new FormData();
    formData.append("image", selectedFile);
    const explainRequested = explainToggle.checked;
    if (explainRequested) {
      formData.append("explain", "1");
    }
    setLoading(true);

    try {
      const response = await fetch(form.action, { method: "POST", body: formData });
      const data = await response.json().catch(() => ({}));
      if (response.ok) {
        showResult(data, explainRequested);
      } else {
        clearResult();
        showError(data.error || "Sorry, the image could not be classified (error " + response.status + ").");
      }
    } catch (error) {
      clearResult();
      showError("Could not reach the server. Please check that the app is still running and try again.");
    } finally {
      setLoading(false);
    }
  });
})();
