// Starts the Go2-W playground when it scrolls into view.
// If WebGL/WebAssembly is missing or loading fails, the looping video stays.
const root = document.getElementById('pg');
const status = document.getElementById('pg-status');

function webglOK() {
  try { return !!document.createElement('canvas').getContext('webgl2'); } catch { return false; }
}

async function boot() {
  if (!webglOK() || typeof WebAssembly !== 'object') {
    root.classList.add('pg-failed');
    status.textContent = 'Your browser cannot run the live simulator, here is a recording instead.';
    return;
  }
  try {
    const { startPlayground } = await import('./playground.js');
    await startPlayground(root, {
      onProgress: (msg) => { status.textContent = msg; },
      onReady: () => root.classList.add('pg-ready'),
    });
  } catch (err) {
    console.error(err);
    root.classList.add('pg-failed');
    status.textContent = 'The live simulator could not start, here is a recording instead.';
  }
}

if (root) {
  const io = new IntersectionObserver((entries) => {
    if (entries.some((e) => e.isIntersecting)) { io.disconnect(); boot(); }
  }, { rootMargin: '300px' });
  io.observe(root);
}
