const fileInput = document.getElementById("fileInput");
const generateBtn = document.getElementById("generateBtn");
const statusText = document.getElementById("status");
const originalPreview = document.getElementById("originalPreview");
const generatedPreview = document.getElementById("generatedPreview");
const downloadLink = document.getElementById("downloadLink");

function setStatus(message) {
  statusText.textContent = message;
}

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  if (!file) {
    return;
  }

  const reader = new FileReader();
  reader.onload = (event) => {
    originalPreview.src = event.target?.result || "";
  };
  reader.readAsDataURL(file);
  generatedPreview.removeAttribute("src");
  downloadLink.classList.add("hidden");
  setStatus("");
});

generateBtn.addEventListener("click", async () => {
  const file = fileInput.files?.[0];
  if (!file) {
    setStatus("Please select an image first.");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);

  generateBtn.disabled = true;
  setStatus("Generating Monet-style output...");

  try {
    const response = await fetch("/generate", {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(errorText || "Request failed");
    }

    const blob = await response.blob();
    const objectUrl = URL.createObjectURL(blob);
    generatedPreview.src = objectUrl;
    downloadLink.href = objectUrl;
    downloadLink.classList.remove("hidden");
    setStatus("Done. You can preview and download the output.");
  } catch (error) {
    console.error(error);
    setStatus("Generation failed. Check model path and server logs.");
  } finally {
    generateBtn.disabled = false;
  }
});
