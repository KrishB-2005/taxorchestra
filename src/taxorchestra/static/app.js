"use strict";

// Everything from the server goes in through textContent. Payer and employer
// names come out of uploaded PDFs, so none of it is trusted as markup.
const $ = (id) => document.getElementById(id);
const SAMPLES = ["w2-northwind.pdf", "1099int-cedar-ridge.pdf"];

let samples = null;
let downloadUrl = null;

function add(parent, tag, text, className) {
  const node = parent.appendChild(document.createElement(tag));
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

function showError(body) {
  const box = $("error");
  box.replaceChildren();
  let message = body.message || "Something went wrong. Try again.";
  if (body.document) message = `Document ${body.document}: ${message}`;
  add(box, "span", message);
  const details = body.fields
    ? body.fields.map((f) => `${f.field.replaceAll("_", " ")}: ${f.message}`)
    : (body.issues || []).map((i) =>
        i.field === "taxpayer_ssn"
          ? "The SSN on a W-2 does not match anyone on this return."
          : `${i.field.replaceAll("_", " ")} (${i.citation || "arithmetic check"})`);
  if (details.length) {
    const list = box.appendChild(document.createElement("ul"));
    details.forEach((d) => add(list, "li", d));
  }
  box.hidden = false;
}

function showResult(body) {
  const dollars = (n) => "$" + Number(n).toLocaleString("en-US");
  const amount = (key) => Number(body.lines.find((l) => l.key === key)?.amount || 0);
  const owed = amount("amount_owed");
  const refund = amount("refund_overpaid");
  const balance = owed > 0 ? `${dollars(owed)} owed` : refund > 0 ? `${dollars(refund)} refund` : "nothing owed";
  $("summary").textContent =
    `Tax year ${body.tax_year}: ${balance}. ${body.fields_written} boxes filled in.`;

  const bytes = Uint8Array.from(atob(body.pdf_base64), (c) => c.charCodeAt(0));
  if (downloadUrl) URL.revokeObjectURL(downloadUrl);
  downloadUrl = URL.createObjectURL(new Blob([bytes], { type: "application/pdf" }));
  $("download").href = downloadUrl;

  $("warnings").replaceChildren();
  body.warnings.forEach((w) => add($("warnings"), "li", w.message));

  $("lines").replaceChildren();
  body.lines.filter((l) => Number(l.amount) !== 0).forEach((l) => {
    const row = $("lines").insertRow();
    add(row, "td", l.line);
    add(row, "td", dollars(l.amount), "amount");
    add(row, "td", l.derivation);
  });
  $("result").hidden = false;
  $("result").scrollIntoView({ behavior: "smooth", block: "start" });
}

$("use-samples").addEventListener("click", async () => {
  $("error").hidden = true;
  try {
    samples = await Promise.all(SAMPLES.map(async (name) => {
      const response = await fetch(`/samples/${name}`);
      if (!response.ok) throw new Error(name);
      return new File([await response.blob()], name, { type: "application/pdf" });
    }));
    $("documents").value = "";
    $("chosen").textContent = "Using the sample W-2 and 1099-INT.";
  } catch {
    samples = null;
    showError({ message: "The samples could not be loaded. Try again." });
  }
});

$("documents").addEventListener("change", () => {
  samples = null;
  $("chosen").textContent = "";
});

// Disabled as well as hidden, so the browser neither requires nor sends it.
function showSpouse() {
  const joint = $("filing_status").value === "married_filing_jointly";
  $("spouse").hidden = $("spouse").disabled = !joint;
}
$("filing_status").addEventListener("change", showSpouse);
showSpouse();  // a reload can restore an earlier choice without an event

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("error").hidden = true;
  $("result").hidden = true;

  const data = new FormData($("form"));
  data.set("state", data.get("state").toUpperCase());
  const files = samples || [...$("documents").files];
  data.delete("documents");
  files.forEach((f) => data.append("documents", f));
  if (!files.length) {
    showError({ message: "Choose at least one document, or use the samples." });
    return;
  }

  const button = $("submit");
  const label = button.textContent;
  button.disabled = true;
  button.textContent = "Filling in the form…";
  try {
    const response = await fetch("/returns", { method: "POST", body: data });
    const body = await response.json().catch(() => ({}));
    if (response.ok) showResult(body);
    else showError(body);
  } catch {
    showError({ message: "The server could not be reached. Try again." });
  } finally {
    button.disabled = false;
    button.textContent = label;
  }
});
