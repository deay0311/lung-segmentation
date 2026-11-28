const metric = document.querySelector("#chart-metric");

if (metric) {
  const charts = document.querySelectorAll(".chart[data-metric]");
  const update = () => {
    for (const chart of charts) {
      chart.hidden = chart.dataset.metric !== metric.value;
    }
  };
  metric.closest(".chart-switch").hidden = false;
  metric.addEventListener("change", update);
  update();
}
