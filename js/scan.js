/*
 * Camera capture: photo -> on-device recognition -> board.
 *
 * The heavy lifting lives in js/vision.js (computer vision) and js/model.js
 * (digit classifier); this file only deals with the browser bits: file input,
 * getUserMedia, progress UI and painting the recognised grid back on screen.
 */
(function () {
  "use strict";

  var dialog = null;
  var video = null;
  var stream = null;
  var result = null;
  var busy = false;

  function byId(id) {
    return document.getElementById(id);
  }

  function setProgress(text, tone) {
    var el = byId("scan-progress");
    if (!el) return;
    el.textContent = text || "";
    el.dataset.tone = tone || "";
  }

  function showPanel(name) {
    ["intro", "live", "result"].forEach(function (panel) {
      byId("scan-" + panel).hidden = panel !== name;
    });
  }

  function tick() {
    return new Promise(function (resolve) {
      setTimeout(resolve, 30);
    });
  }

  /* ---------------------------------------------------------------- *
   * Lifecycle
   * ---------------------------------------------------------------- */

  function open() {
    reset();
    if (dialog && !dialog.open) dialog.showModal();
  }

  function close() {
    stopLive();
    if (dialog && dialog.open) dialog.close();
  }

  function reset() {
    stopLive();
    result = null;
    busy = false;
    showPanel("intro");
    setProgress("");
    var file = byId("scan-file");
    if (file) file.value = "";
  }

  /* ---------------------------------------------------------------- *
   * Live camera
   * ---------------------------------------------------------------- */

  function cameraError(err) {
    var name = err && err.name ? err.name : "Error";
    if (name === "NotAllowedError" || name === "SecurityError") {
      return "Camera permission denied. Use “Take / choose a photo” instead.";
    }
    if (name === "NotFoundError" || name === "OverconstrainedError") {
      return "No camera found on this device.";
    }
    if (name === "NotReadableError") {
      return "The camera is busy in another app or tab.";
    }
    return "Camera unavailable (" + name + ").";
  }

  function startLive() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setProgress("This browser has no camera API — use the photo button.", "error");
      return;
    }
    setProgress("Starting the camera…");
    navigator.mediaDevices
      .getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 1920 },
          height: { ideal: 1080 },
        },
      })
      .then(function (media) {
        stream = media;
        video.srcObject = media;
        return video.play();
      })
      .then(function () {
        showPanel("live");
        setProgress("");
      })
      .catch(function (err) {
        setProgress(cameraError(err), "error");
      });
  }

  function stopLive() {
    if (stream) {
      stream.getTracks().forEach(function (track) {
        track.stop();
      });
      stream = null;
    }
    if (video) video.srcObject = null;
  }

  function captureFrame() {
    var w = video.videoWidth;
    var h = video.videoHeight;
    if (!w || !h) throw new Error("The camera has not produced a frame yet");
    var scale = Math.min(1, 1600 / Math.max(w, h));
    var canvas = document.createElement("canvas");
    canvas.width = Math.round(w * scale);
    canvas.height = Math.round(h * scale);
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas;
  }

  /* ---------------------------------------------------------------- *
   * Image sources
   * ---------------------------------------------------------------- */

  function imageFromFile(file) {
    if (window.createImageBitmap) {
      return createImageBitmap(file).catch(function () {
        return imageFromUrl(URL.createObjectURL(file), true);
      });
    }
    return imageFromUrl(URL.createObjectURL(file), true);
  }

  function imageFromUrl(url, revoke) {
    return new Promise(function (resolve, reject) {
      var img = new Image();
      img.onload = function () {
        if (revoke) URL.revokeObjectURL(url);
        resolve(img);
      };
      img.onerror = function () {
        if (revoke) URL.revokeObjectURL(url);
        reject(new Error("That file could not be decoded as an image"));
      };
      img.src = url;
    });
  }

  /* ---------------------------------------------------------------- *
   * The pipeline
   * ---------------------------------------------------------------- */

  function process(source) {
    if (busy) return Promise.resolve(null);
    busy = true;
    showPanel("none");
    setProgress("Looking for the grid…");

    return tick()
      .then(function () {
        var res = window.SudokuVision.recognizePuzzle(source, window.SudokuModel.classify, {
          onProgress: function (stage) {
            setProgress(stage.charAt(0).toUpperCase() + stage.slice(1) + "…");
          },
        });
        result = res;
        if (!res.ok) {
          showPanel("intro");
          setProgress(res.message || "That image could not be read.", "error");
          return null;
        }
        drawResult(res);
        showPanel("result");
        if (!res.clipped) setProgress("");
        return res;
      })
      .catch(function (err) {
        showPanel("intro");
        setProgress("Recognition failed: " + (err && err.message ? err.message : err), "error");
        return null;
      })
      .then(function (res) {
        busy = false;
        return res;
      });
  }

  function roundRect(ctx, x, y, w, h, r) {
    if (ctx.roundRect) {
      ctx.beginPath();
      ctx.roundRect(x, y, w, h, r);
      return;
    }
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  function drawResult(res) {
    var size = res.warpedSize;
    var canvas = byId("scan-warp");
    canvas.width = size;
    canvas.height = size;
    var ctx = canvas.getContext("2d");

    var image = ctx.createImageData(size, size);
    for (var i = 0; i < size * size; i++) {
      var v = Math.max(0, Math.min(255, res.warped[i]));
      image.data[i * 4] = v;
      image.data[i * 4 + 1] = v;
      image.data[i * 4 + 2] = v;
      image.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(image, 0, 0);

    var cell = size / 9;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font =
      "700 " + Math.round(cell * 0.58) + "px ui-sans-serif, system-ui, 'Segoe UI', Arial";

    var clues = 0;
    var uncertain = 0;
    for (var index = 0; index < 81; index++) {
      var digit = res.digits[index];
      if (!digit) continue;
      clues++;
      var row = Math.floor(index / 9);
      var col = index % 9;
      var x = res.colLines[col];
      var y = res.rowLines[row];
      var w = res.colLines[col + 1] - x;
      var h = res.rowLines[row + 1] - y;
      var low = res.conf[index] < 0.6;
      if (low) uncertain++;

      ctx.fillStyle = low ? "rgba(253, 224, 138, 0.92)" : "rgba(255, 255, 255, 0.88)";
      roundRect(ctx, x + w * 0.13, y + h * 0.13, w * 0.74, h * 0.74, cell * 0.16);
      ctx.fill();

      ctx.fillStyle = low ? "#b45309" : "#1d4ed8";
      ctx.fillText(String(digit), x + w / 2, y + h / 2 + cell * 0.02);
    }

    var stats = byId("scan-stats");
    stats.textContent =
      "Read " +
      clues +
      " clues in " +
      Math.round(res.ms) +
      " ms" +
      (uncertain ? " · " + uncertain + " uncertain (amber) — check those" : "") +
      ".";

    if (res.clipped) {
      setProgress(
        "Heads up: the grid runs into the edge of the photo, so part of it is out of frame. " +
          "For a reliable read, reframe with a little margin around the whole puzzle.",
        "warn"
      );
    }
  }

  function apply() {
    if (!result || !result.ok) return;
    window.SudokuApp.setScanResult(result.digits, result.conf);
    close();
  }

  /* ---------------------------------------------------------------- *
   * Entry points
   * ---------------------------------------------------------------- */

  function handleFile(file) {
    if (!file) return;
    imageFromFile(file)
      .then(function (img) {
        return process(img);
      })
      .catch(function (err) {
        setProgress(err.message || "That file is not an image.", "error");
      });
  }

  function loadDemo() {
    setProgress("Loading the demo photo…");
    imageFromUrl("./assets/demo-puzzle.jpg", false)
      .then(function (img) {
        return process(img);
      })
      .catch(function () {
        setProgress("Demo photo not found in assets/.", "error");
      });
  }

  /* Drag & drop / clipboard images work anywhere on the page. */
  function firstImageFile(list) {
    for (var i = 0; list && i < list.length; i++) {
      if (list[i].type && list[i].type.indexOf("image/") === 0) return list[i];
    }
    return null;
  }

  function onPaste(event) {
    var items = event.clipboardData && event.clipboardData.items;
    if (!items) return;
    for (var i = 0; i < items.length; i++) {
      if (items[i].type.indexOf("image/") === 0) {
        var file = items[i].getAsFile();
        if (file) {
          event.preventDefault();
          open();
          handleFile(file);
          return;
        }
      }
    }
  }

  function onDrop(event) {
    var files = event.dataTransfer && event.dataTransfer.files;
    if (!files || !files.length) return;
    var file = firstImageFile(files);
    if (!file) return;
    event.preventDefault();
    open();
    handleFile(file);
  }

  function init() {
    dialog = byId("scan-dialog");
    video = byId("scan-video");
    if (!dialog || !video) return;

    byId("scan-btn").addEventListener("click", open);
    byId("scan-close").addEventListener("click", close);
    byId("scan-file").addEventListener("change", function (event) {
      var file = event.target.files && event.target.files[0];
      if (file) handleFile(file);
    });
    byId("scan-live-btn").addEventListener("click", startLive);
    byId("scan-stop").addEventListener("click", function () {
      stopLive();
      showPanel("intro");
    });
    byId("scan-shoot").addEventListener("click", function () {
      try {
        var frame = captureFrame();
        stopLive();
        process(frame);
      } catch (err) {
        setProgress(err.message, "error");
      }
    });
    byId("scan-apply").addEventListener("click", apply);
    byId("scan-retry").addEventListener("click", reset);
    byId("scan-demo-btn").addEventListener("click", loadDemo);

    dialog.addEventListener("close", stopLive);
    dialog.addEventListener("cancel", stopLive);

    document.addEventListener("paste", onPaste);
    document.addEventListener("dragover", function (event) {
      // During dragover the file list is empty; only `types` reveals a file drag.
      var types = event.dataTransfer && event.dataTransfer.types;
      if (!types) return;
      for (var i = 0; i < types.length; i++) {
        if (types[i] === "Files") {
          event.preventDefault();
          return;
        }
      }
    });
    document.addEventListener("drop", onDrop);
  }

  window.SudokuScan = {
    open: open,
    close: close,
    process: process,
    loadDemo: loadDemo,
    /* used by the headless test harness */
    recognize: function (source) {
      return window.SudokuVision.recognizePuzzle(source, window.SudokuModel.classify, {});
    },
  };

  init();
})();
