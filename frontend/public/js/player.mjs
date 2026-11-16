/**
 * Video Player Transport, Scrubbing, Real Audio & Keyboard Controls
 */
export function initPlayerControls({
  video,
  timelineSlider,
  btnPlayPause,
  btnSpeed,
  btnMute,
  volumeSlider,
  onSeek,
}) {
  const SPEEDS = [1.0, 0.5, 0.25];
  let speedIdx = 0;
  let isScrubbing = false;

  function updatePlayButton() {
    if (!btnPlayPause) return;
    if (video.paused) {
      btnPlayPause.textContent = "▶ Phát";
      btnPlayPause.classList.remove("active");
    } else {
      btnPlayPause.textContent = "⏸ Dừng";
      btnPlayPause.classList.add("active");
    }
  }

  function updateAudioButton() {
    if (!btnMute) return;
    if (video.muted || video.volume === 0) {
      btnMute.textContent = "🔇 Tắt tiếng";
      btnMute.classList.remove("active");
    } else {
      btnMute.textContent = `🔊 ${Math.round(video.volume * 100)}%`;
      btnMute.classList.add("active");
    }
    if (volumeSlider) {
      volumeSlider.value = video.muted ? "0" : String(Math.round(video.volume * 100));
    }
  }

  btnPlayPause?.addEventListener("click", () => {
    if (video.paused) {
      video.play().catch(() => {});
    } else {
      video.pause();
    }
    updatePlayButton();
  });

  btnSpeed?.addEventListener("click", () => {
    speedIdx = (speedIdx + 1) % SPEEDS.length;
    video.playbackRate = SPEEDS[speedIdx];
    btnSpeed.textContent = `${SPEEDS[speedIdx]}x`;
  });

  btnMute?.addEventListener("click", () => {
    video.muted = !video.muted;
    if (!video.muted && video.volume === 0) {
      video.volume = 0.8;
    }
    updateAudioButton();
  });

  volumeSlider?.addEventListener("input", (e) => {
    const val = Number(e.target.value) / 100;
    video.volume = val;
    video.muted = val === 0;
    updateAudioButton();
  });

  // Smooth Scrubbing
  timelineSlider?.addEventListener("pointerdown", () => {
    isScrubbing = true;
    if (!video.paused) video.pause();
  });

  timelineSlider?.addEventListener("input", (e) => {
    const fIdx = Number(e.target.value);
    if (onSeek) onSeek(fIdx);
  });

  timelineSlider?.addEventListener("change", (e) => {
    isScrubbing = false;
    const fIdx = Number(e.target.value);
    if (onSeek) onSeek(fIdx);
  });

  video.addEventListener("play", updatePlayButton);
  video.addEventListener("pause", updatePlayButton);
  video.addEventListener("volumechange", updateAudioButton);

  // Global Keyboard shortcuts
  window.addEventListener("keydown", (e) => {
    // Avoid capturing inputs in text boxes
    if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;

    if (e.code === "Space") {
      e.preventDefault();
      if (video.paused) video.play().catch(() => {});
      else video.pause();
      updatePlayButton();
    } else if (e.code === "ArrowLeft") {
      e.preventDefault();
      video.pause();
      const fps = 30;
      video.currentTime = Math.max(0, video.currentTime - 1 / fps);
    } else if (e.code === "ArrowRight") {
      e.preventDefault();
      video.pause();
      const fps = 30;
      video.currentTime = Math.min(video.duration || 999, video.currentTime + 1 / fps);
    } else if (e.code === "KeyM") {
      e.preventDefault();
      video.muted = !video.muted;
      updateAudioButton();
    }
  });

  return {
    isScrubbing: () => isScrubbing,
    updatePlayButton,
    updateAudioButton,
  };
}

