(function () {
  const params = new URLSearchParams(window.location.search);
  if (params.get('autobench') !== '1') return;

  function sleep(ms) {
    return new Promise((resolve) => window.setTimeout(resolve, ms));
  }

  function ensureOutputNode() {
    let node = document.getElementById('benchmark-output');
    if (!node) {
      node = document.createElement('pre');
      node.id = 'benchmark-output';
      node.style.whiteSpace = 'pre-wrap';
      node.style.position = 'fixed';
      node.style.left = '8px';
      node.style.bottom = '8px';
      node.style.zIndex = '9999';
      node.style.maxWidth = 'min(720px, calc(100vw - 16px))';
      node.style.maxHeight = '40vh';
      node.style.overflow = 'auto';
      node.style.padding = '12px';
      node.style.border = '1px solid rgba(255,255,255,0.2)';
      node.style.background = 'rgba(0,0,0,0.85)';
      node.style.color = '#fff';
      document.body.appendChild(node);
    }
    return node;
  }

  function installObservers() {
    window.__perfBench = {
      mutations: 0,
      mutationNodes: 0,
      longTasks: 0,
      longTaskDuration: 0,
      playbackActive: false,
      playbackMutations: 0,
      playbackMutationNodes: 0,
      playbackLongTasks: 0,
      playbackLongTaskDuration: 0,
      observedFrameChanges: 0,
      lastObservedFrame: 0,
      framePoller: null,
    };

    const observer = new MutationObserver((records) => {
      let nodeDelta = 0;
      for (const record of records) {
        nodeDelta += record.addedNodes.length + record.removedNodes.length;
        if (record.type === 'attributes' || record.type === 'characterData') {
          nodeDelta += 1;
        }
      }
      window.__perfBench.mutations += records.length;
      window.__perfBench.mutationNodes += nodeDelta;
      if (window.__perfBench.playbackActive) {
        window.__perfBench.playbackMutations += records.length;
        window.__perfBench.playbackMutationNodes += nodeDelta;
      }
    });

    const startObserve = () => {
      observer.observe(document.documentElement, {
        subtree: true,
        childList: true,
        attributes: true,
        characterData: true,
      });
    };

    if (document.documentElement) startObserve();
    else document.addEventListener('DOMContentLoaded', startObserve, { once: true });

    if (window.PerformanceObserver) {
      const perfObserver = new PerformanceObserver((list) => {
        for (const entry of list.getEntries()) {
          window.__perfBench.longTasks += 1;
          window.__perfBench.longTaskDuration += entry.duration;
          if (window.__perfBench.playbackActive) {
            window.__perfBench.playbackLongTasks += 1;
            window.__perfBench.playbackLongTaskDuration += entry.duration;
          }
        }
      });
      perfObserver.observe({ type: 'longtask', buffered: true });
    }
  }

  function collectInitial() {
    const resources = performance.getEntriesByType('resource');
    return {
      readyMs: window.__benchmarkReadyAt || performance.now(),
      domNodes: document.querySelectorAll('*').length,
      imgElements: document.images.length,
      videoElements: document.querySelectorAll('video').length,
      keyframeImages: document.querySelectorAll('.keyframe-item img').length,
      imageResourceCount: resources.filter((entry) => /\.(jpg|jpeg|png|gif|webp)(\?|$)/i.test(entry.name)).length,
      videoResourceCount: resources.filter((entry) => /\.(mp4|webm|mov|m4v)(\?|$)/i.test(entry.name)).length,
      jsHeapUsedMb: performance.memory ? performance.memory.usedJSHeapSize / (1024 * 1024) : null,
    };
  }

  async function collectPlayback() {
    const app = window.__app__;
    window.__perfBench.playbackActive = true;
    window.__perfBench.observedFrameChanges = 0;
    window.__perfBench.lastObservedFrame = app.currentFrame || 0;
    if (window.__perfBench.framePoller) {
      clearInterval(window.__perfBench.framePoller);
    }
    window.__perfBench.framePoller = setInterval(() => {
      const nextFrame = window.__app__?.currentFrame ?? 0;
      if (nextFrame !== window.__perfBench.lastObservedFrame) {
        window.__perfBench.observedFrameChanges += 1;
        window.__perfBench.lastObservedFrame = nextFrame;
      }
    }, 16);

    app.toggleComparePlayback();
    await sleep(3200);

    if (app.comparePlaying) {
      app.toggleComparePlayback();
    }
    window.__perfBench.playbackActive = false;
    if (window.__perfBench.framePoller) {
      clearInterval(window.__perfBench.framePoller);
      window.__perfBench.framePoller = null;
    }

    return {
      finalFrame: app.currentFrame,
      observedFrameChanges: window.__perfBench.observedFrameChanges,
      playbackMutations: window.__perfBench.playbackMutations,
      playbackMutationNodes: window.__perfBench.playbackMutationNodes,
      playbackLongTasks: window.__perfBench.playbackLongTasks,
      playbackLongTaskDurationMs: window.__perfBench.playbackLongTaskDuration,
      jsHeapUsedMbAfterPlayback: performance.memory ? performance.memory.usedJSHeapSize / (1024 * 1024) : null,
    };
  }

  async function main() {
    installObservers();
    const output = ensureOutputNode();
    const deadline = Date.now() + 30000;
    while (!window.__benchmarkReady && Date.now() < deadline) {
      await sleep(100);
    }
    if (!window.__benchmarkReady || !window.__app__) {
      output.textContent = JSON.stringify({ error: 'benchmark app not ready' });
      return;
    }
    await sleep(1200);
    const initial = collectInitial();
    const playback = await collectPlayback();
    output.textContent = JSON.stringify({ scenario: params.get('scenario') || '', ...initial, ...playback });
    document.body.setAttribute('data-benchmark-complete', '1');
  }

  window.addEventListener('load', () => {
    main().catch((error) => {
      const output = ensureOutputNode();
      output.textContent = JSON.stringify({ error: error.message });
    });
  }, { once: true });
})();
