"use strict";

const data = JSON.parse(document.querySelector("#experiment-data").textContent);
const svgNS = "http://www.w3.org/2000/svg";

function svgElement(tag, attributes, text) {
  const element = document.createElementNS(svgNS, tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  if (text !== undefined) element.textContent = text;
  return element;
}

function chart(name, rows, series, [minimum, maximum], xLabels, markers = []) {
  const panel = document.querySelector('[data-curve="' + name + '"]');
  if (!panel || !rows.length) return () => {};
  const svg = svgElement("svg", { viewBox: "0 0 360 205", role: "img",
    "aria-label": panel.querySelector("figcaption").textContent });
  const x = (index) => 58 + (rows.length === 1 ? 0 : index * 278 / (rows.length - 1));
  const y = (value) => 172 - (value - minimum) * 146 / (maximum - minimum);
  for (const value of [minimum, (minimum + maximum) / 2, maximum]) {
    svg.append(svgElement("line", { x1: 58, x2: 336, y1: y(value), y2: y(value), class: "grid-line" }));
    svg.append(svgElement("text", { x: 52, y: y(value) + 4, "text-anchor": "end" },
      new Intl.NumberFormat("ko-KR", { maximumFractionDigits: 4 }).format(value)));
  }
  for (const [index, text] of xLabels) {
    svg.append(svgElement("text", { x: x(index), y: 194, "text-anchor": "middle" }, text));
  }
  for (const [index, style] of markers) {
    svg.append(svgElement("line", { x1: x(index), x2: x(index), y1: 26, y2: 172, class: style }));
  }
  const dots = [];
  for (const [key, style] of series) {
    svg.append(svgElement("polyline", { class: style,
      points: rows.map((row, index) => x(index) + "," + y(row[key])).join(" ") }));
    dots.push(svgElement("circle", { class: style, r: 4, visibility: "hidden" }));
  }
  svg.append(...dots);
  panel.append(svg);
  panel.hidden = false;
  return (index) => dots.forEach((dot, position) => {
    dot.setAttribute("cx", x(index));
    dot.setAttribute("cy", y(rows[index][series[position][0]]));
    dot.removeAttribute("visibility");
  });
}

const signed = (value, digits) => (value >= 0 ? "+" : "") + value.toFixed(digits);
const scoreChange = (value) => signed(value * 100, 4) + "%p";

if (data.summary) {
  const val = data.validation;
  const baseline = val.findIndex((row) => row.threshold === data.summary.baseline_threshold);
  const selected = val.findIndex((row) => row.threshold === data.summary.selected_threshold);
  const marks = [[baseline, "baseline-marker"], [selected, "selected-marker"]];
  const labels = [0, baseline, val.length - 1].map((index) => [index, val[index].threshold.toFixed(3)]);
  const maxPixels = Math.max(1, ...val.flatMap((row) => [row.fp, row.fn]));
  function scoreDomain(key) {
    const scores = val.map((row) => row[key]);
    const low = Math.max(0, (Math.floor(Math.min(...scores) * 10000) - 1) / 10000);
    const high = Math.min(1, (Math.ceil(Math.max(...scores) * 10000) + 1) / 10000);
    return [low, high];
  }
  const highlight = [
    chart("validation-dice", val, [["dice", "blue-series"]], scoreDomain("dice"), labels, marks),
    chart("validation-iou", val, [["iou", "teal-series"]], scoreDomain("iou"), labels, marks),
    chart("validation-pixels", val, [["fp", "red-series"], ["fn", "blue-series"]], [0, maxPixels], labels, marks),
  ];

  const slider = document.querySelector("#validation-threshold");
  const output = document.querySelector("#val-value");
  const delta = document.querySelector("#val-delta");
  const images = document.querySelector("#val-images");
  const sort = document.querySelector("#val-sort");
  const valRows = document.querySelectorAll("[data-val-index]");
  function updateValidation() {
    const index = Number(slider.value);
    const row = val[index];
    const changes = row.delta;
    const threshold = row.threshold.toFixed(3);
    output.value = threshold;
    slider.setAttribute("aria-valuetext", threshold);
    delta.textContent = "Dice " + row.dice.toFixed(6) + " (" + scoreChange(changes.dice) +
      ") · IoU " + row.iou.toFixed(6) + " (" + scoreChange(changes.iou) +
      ") · FP " + row.fp + " (" + signed(changes.fp, 0) + ") · FN " + row.fn +
      " (" + signed(changes.fn, 0) + ") 픽셀. 괄호는 기존값 대비 변화입니다.";
    valRows.forEach((element) => element.classList.toggle("current", Number(element.dataset.valIndex) === index));
    highlight.forEach((draw) => draw(index));

    const key = sort.value;
    const rows = [...data.validation_images[index]];
    if (key !== "filename") {
      const direction = key === "fp" || key === "fn" ? -1 : 1;
      rows.sort((a, b) => direction * (a[key] - b[key]));
    }
    const table = document.createDocumentFragment();
    for (const item of rows) {
      const row = document.createElement("tr");
      const filename = document.createElement("th");
      filename.scope = "row";
      filename.textContent = item.filename;
      row.append(filename);
      for (const value of [item.dice.toFixed(6), item.iou.toFixed(6), item.fp, item.fn]) {
        const cell = row.insertCell();
        cell.textContent = value;
      }
      table.append(row);
    }
    images.replaceChildren(table);
  }
  slider.value = selected;
  slider.addEventListener("input", updateValidation);
  sort.addEventListener("change", updateValidation);
  updateValidation();
  document.querySelector("#val-control").hidden = false;
  document.querySelector("#val-details").hidden = false;

  const testRows = document.querySelector("#test-images");
  const allRows = [...testRows.rows];
  const search = document.querySelector("#test-search");
  const testSort = document.querySelector("#test-sort");
  function updateTest() {
    const query = search.value.trim().toLowerCase();
    const [key, order] = testSort.value.split("-");
    const rows = [...allRows];
    if (key !== "filename") rows.sort((a, b) =>
      (order === "asc" ? 1 : -1) * (Number(a.dataset[key]) - Number(b.dataset[key])));
    let visible = 0;
    for (const row of rows) {
      row.hidden = !row.dataset.name.toLowerCase().includes(query);
      if (!row.hidden) visible++;
    }
    testRows.append(...rows);
    document.querySelector("#test-count").textContent = visible + " / " + rows.length + "장";
  }
  search.addEventListener("input", updateTest);
  testSort.addEventListener("change", updateTest);
  updateTest();
  document.querySelector("#test-controls").hidden = false;

  const cases = [...document.querySelectorAll(".experiment-case")];
  function revealCase(focus) {
    const selectedCase = cases.find((item) => "#" + item.id === location.hash);
    for (const item of cases) item.hidden = selectedCase ? item !== selectedCase : !item.hasAttribute("data-example");
    if (selectedCase && focus) selectedCase.querySelector("h3").focus();
  }
  window.addEventListener("hashchange", () => revealCase(true));
  revealCase(false);
}

if (data.history.length) {
  const history = data.history;
  const indices = [...new Set([0, Math.floor((history.length - 1) / 2), history.length - 1])];
  const labels = indices.map((index) => [index, history[index].epoch]);
  const marks = [[data.best_epoch - 1, "selected-marker"]];
  const lossMax = Math.max(0.01, ...history.map((row) => row.train_loss));
  chart("training-loss", history, [["train_loss", "blue-series"]], [0, lossMax], labels, marks);
  chart("training-metrics", history, [["val_dice", "blue-series"], ["val_iou", "teal-series"]], [0, 1], labels, marks);
}

const zoom = document.querySelector("#threshold-zoom");
for (const link of document.querySelectorAll("[data-zoom]")) {
  link.addEventListener("click", (event) => {
    if (!zoom.showModal || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    const image = zoom.querySelector("img");
    image.src = link.href;
    image.alt = link.querySelector("img").alt;
    zoom.showModal();
  });
}
