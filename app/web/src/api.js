export async function request(url, options = {}) {
  const response = await fetch(url, { cache: "no-store", ...options });
  let body = {};
  try {
    body = await response.json();
  } catch {
    if (response.ok) {
      throw new Error("The server returned an invalid response.");
    }
  }
  return { response, body };
}

function responseFilename(response, fallbackFilename) {
  const disposition = response.headers.get("content-disposition");
  if (!disposition) return fallbackFilename;

  const extended = /(?:^|;)\s*filename\*\s*=\s*UTF-8''([^;]+)/i.exec(disposition);
  if (extended) {
    try {
      return decodeURIComponent(extended[1].trim());
    } catch (problem) {
      if (problem instanceof URIError) {
        throw new Error("The server returned an invalid download filename.");
      }
      throw problem;
    }
  }

  const plain = /(?:^|;)\s*filename\s*=\s*"([^"]*)"/i.exec(disposition);
  return plain?.[1] || fallbackFilename;
}

export async function downloadFile(url, fallbackFilename) {
  const response = await fetch(url, { cache: "no-store" });
  if (!response.ok) {
    let detail = `Download failed (${response.status}).`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string" && body.detail) detail = body.detail;
    } catch {
      // Keep the generic HTTP failure if the server response is not JSON.
    }
    throw new Error(detail);
  }

  const downloadName = responseFilename(response, fallbackFilename);
  const objectUrl = URL.createObjectURL(await response.blob());
  const link = document.createElement("a");
  link.href = objectUrl;
  link.download = downloadName;
  link.click();
  setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
}

export function errorMessage(problem) {
  return problem instanceof Error ? problem.message : "An unexpected error occurred.";
}
