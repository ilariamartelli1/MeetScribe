import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import TranscriptDownload from "./TranscriptDownload.jsx";
import "./styles.css";

const root = document.querySelector("#root");
if (!root) throw new Error("The MeetScribe app root is missing.");

createRoot(root).render(
  <StrictMode>
    <TranscriptDownload />
  </StrictMode>,
);
