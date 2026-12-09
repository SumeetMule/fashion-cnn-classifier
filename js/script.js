
const form = document.getElementById("uploadForm");
const input = document.getElementById("imageFile");
const previewWrap = document.getElementById("previewWrap");
const preview = document.getElementById("preview");
const button = document.getElementById("submitButton");
const statusBox = document.getElementById("status");
const resultBox = document.getElementById("result");

// Preview the selected image
input.addEventListener("change", () => {
    const file = input.files && input.files[0];

    resultBox.classList.add("hidden");

    if (!file) {
        previewWrap.classList.add("hidden");
        button.disabled = true;
        return;
    }

    if (!file.type.startsWith("image/")) {
        showStatus("Please select a valid image.", true);
        input.value = "";
        button.disabled = true;
        return;
    }

    if (file.size > 10 * 1024 * 1024) {
        showStatus("Image size must be below 10 MB.", true);
        input.value = "";
        button.disabled = true;
        return;
    }

    preview.src = URL.createObjectURL(file);
    previewWrap.classList.remove("hidden");
    button.disabled = false;
    showStatus("");
});

// Send image to the CNN backend
form.addEventListener("submit", async (event) => {
    event.preventDefault();

    const file = input.files && input.files[0];

    if (!file) {
        showStatus("Please choose an image first.", true);
        return;
    }

    const formData = new FormData();
    formData.append("file", file);

    button.disabled = true;
    button.textContent = "Classifying...";
    resultBox.classList.add("hidden");

    showStatus("CNN is processing your image...");

    try {
        const response = await fetch("/api/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Prediction failed.");
        }

        if (!data.success || !Array.isArray(data.predictions)) {
            throw new Error("Unexpected response from server.");
        }

        resultBox.replaceChildren();

        const heading = document.createElement("h2");
        heading.textContent = "Prediction Results";
        resultBox.appendChild(heading);

        data.predictions.forEach((item, index) => {
            const row = document.createElement("div");
            row.className = "prediction";

            const name = document.createElement("span");
            name.textContent = `${index + 1}. ${item.class}`;

            const track = document.createElement("div");
            track.className = "track";

            const fill = document.createElement("div");
            fill.className = "fill";
            fill.style.width = `${item.confidence}%`;

            track.appendChild(fill);

            const score = document.createElement("strong");
            score.textContent = `${item.confidence}%`;

            row.append(name, track, score);
            resultBox.appendChild(row);
        });

        resultBox.classList.remove("hidden");
        showStatus("Classification completed successfully.");

    } catch (error) {
        showStatus(error.message, true);

    } finally {
        button.disabled = !input.files.length;
        button.textContent = "Classify Image";
    }
});

// Display status messages
function showStatus(message, isError = false) {
    statusBox.textContent = message;
    statusBox.classList.toggle("error", isError);
}
