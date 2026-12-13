const zoom = document.querySelector("#image-zoom");

for (const image of document.querySelectorAll(".image-link img")) {
  const link = image.parentElement;
  const frame = link.parentElement;
  const loading = frame.querySelector(".image-loading");
  const failed = frame.querySelector(".image-failed");

  if (!image.complete) loading.hidden = false;
  image.decode().then(() => {
    loading.hidden = true;
    link.addEventListener("click", (event) => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      if (!zoom.showModal) return;
      event.preventDefault();
      zoom.querySelector("h2").textContent = image.alt;
      const enlarged = zoom.querySelector("img");
      enlarged.src = image.currentSrc;
      enlarged.alt = image.alt;
      zoom.showModal();
    });
  }).catch(() => {
    loading.hidden = true;
    link.hidden = true;
    failed.hidden = false;
  });
}

const opacity = document.querySelector("#overlay-opacity");

if (opacity) {
  const control = opacity.closest(".overlay-control");
  const output = control.querySelector("output");
  const redraw = new Set();

  opacity.addEventListener("input", () => {
    output.value = opacity.value + "%";
    for (const draw of redraw) draw();
  });

  const original = document.querySelector('[data-source="original"]');
  if (original) {
    const originalReady = original.decode();
    for (const frame of document.querySelectorAll("[data-overlay]")) {
      const kind = frame.dataset.overlay;
      const source = frame.closest(".result").querySelector('[data-source="' + kind + '"]');
      if (!source) continue;

      const status = frame.querySelector(".overlay-status");
      const fallback = frame.querySelector("img");
      const canvas = frame.querySelector("canvas");
      if (!fallback) {
        status.textContent = "오버레이 로딩 중";
        frame.setAttribute("aria-busy", "true");
      }

      Promise.all([originalReady, source.decode()]).then(() => {
        const { width, height } = canvas;
        if ([original, source].some((image) =>
          image.naturalWidth !== width || image.naturalHeight !== height
        )) throw new Error("Overlay image dimensions do not match");

        const layer = document.createElement("canvas");
        layer.width = width;
        layer.height = height;
        const mask = layer.getContext("2d");
        const view = canvas.getContext("2d");
        mask.drawImage(source, 0, 0);
        const pixels = mask.getImageData(0, 0, width, height);
        const rgba = pixels.data;
        for (let i = 0; i < rgba.length; i += 4) {
          // The binary prediction and the FP/FN map both use black outside the overlay.
          if (rgba[i] === 0 && rgba[i + 1] === 0 && rgba[i + 2] === 0) {
            rgba[i + 3] = 0;
          } else if (kind === "prediction") {
            rgba.set([0, 218, 196], i);
          }
        }
        mask.putImageData(pixels, 0, 0);

        const draw = () => {
          view.globalAlpha = 1;
          view.drawImage(original, 0, 0);
          view.globalAlpha = Number(opacity.value) / 100;
          view.drawImage(layer, 0, 0);
        };
        draw();
        redraw.add(draw);
        canvas.hidden = false;
        if (fallback) fallback.hidden = true;
        status.hidden = true;
        control.hidden = false;
      }).catch(() => {
        status.textContent = fallback ? "실시간 조절 불가 · 저장된 오버레이" : "오버레이를 불러올 수 없습니다.";
        status.classList.toggle("unavailable", !fallback);
        status.hidden = false;
      }).finally(() => {
        frame.removeAttribute("aria-busy");
      });
    }
    // The original may exist even when there are no model overlays.
    originalReady.catch(() => {});
  }
}
