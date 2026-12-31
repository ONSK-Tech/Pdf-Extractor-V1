const configuredBase = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/+$/, '');
const apiPrefix = configuredBase || (/^\/workspace(?:\/|$)/.test(window.location.pathname) ? '' : '/api');

export const apiUrl = (path) => `${apiPrefix}${path.startsWith('/') ? path : `/${path}`}`;

export async function readHealth(signal) {
  const response = await fetch(apiUrl('/health'), { signal, cache: 'no-store' });
  const data = await response.json();
  if (data.status !== 'healthy' && data.status !== 'standby' && data.status !== 'degraded') {
    throw new Error('Extraction server unavailable');
  }
  return data;
}

export async function readLanguages(signal) {
  const response = await fetch(apiUrl('/languages'), { signal, cache: 'no-store' });
  if (!response.ok) {
    throw new Error('Could not load translation languages');
  }
  return response.json();
}

export async function listExtractions(signal) {
  const response = await fetch(apiUrl('/extractions'), { signal, cache: 'no-store' });
  if (!response.ok) {
    throw new Error('Could not load saved extractions');
  }
  return response.json();
}

export async function loadExtraction(extractionId, signal) {
  const response = await fetch(apiUrl(`/extractions/${encodeURIComponent(extractionId)}`), { signal, cache: 'no-store' });
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    throw new Error(typeof data?.detail === 'string' ? data.detail : 'Could not open saved extraction.');
  }
  return data;
}

export async function deleteExtraction(extractionId, signal) {
  const response = await fetch(apiUrl(`/extractions/${encodeURIComponent(extractionId)}`), {
    method: 'DELETE',
    signal,
    cache: 'no-store',
  });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(
      response.status === 405
        ? 'Restart the backend server to enable deleting saved extractions.'
        : (typeof data?.detail === 'string' ? data.detail : 'Could not delete saved extraction.'),
    );
  }
  return data;
}

export async function inspectPdf(file, signal) {
  const body = new FormData();
  body.set('file', file);
  const response = await fetch(apiUrl('/inspect'), { method: 'POST', body, signal });
  const data = await response.json().catch(() => null);
  if (!response.ok || !Number.isInteger(data?.page_count)) {
    throw new Error(typeof data?.detail === 'string' ? data.detail : 'Page count unavailable. Check the server.');
  }
  return data;
}

export async function preprocessPreview(file, password, signal, options = {}) {
  const body = new FormData();
  body.set('file', file);
  if (password) body.set('password', password);
  body.set('enable_stamp_removal', String(options?.enableStampRemoval !== false));
  let response;
  try {
    response = await fetch(apiUrl('/preprocess-preview'), { method: 'POST', body, signal });
  } catch (err) {
    if (err?.name === 'AbortError') throw err;
    throw new Error('Could not reach the preprocessing preview endpoint. Check that the backend is running.');
  }
  const data = await response.json().catch(() => null);
  if (!response.ok || !Array.isArray(data?.pages)) {
    throw new Error(typeof data?.detail === 'string' ? data.detail : 'Could not create preprocessing preview.');
  }
  return data;
}

export async function readActiveProgress(signal) {
  const response = await fetch(apiUrl('/progress/active'), { signal, cache: 'no-store' });
  if (!response.ok) return { active: false };
  return response.json();
}

export async function readProgress(token, signal) {
  const response = await fetch(apiUrl(`/progress/${encodeURIComponent(token)}`), { signal, cache: 'no-store' });
  if (!response.ok) return null;
  return response.json();
}

export async function stopProgress(token, { force = true, signal } = {}) {
  const suffix = force ? '?force=true' : '';
  const response = await fetch(apiUrl(`/progress/${encodeURIComponent(token)}/stop${suffix}`), {
    method: 'POST',
    signal,
  });
  return response.ok;
}

export async function extractPdf(file, password, onProgress, stopSignal, options = {}) {
  const body = new FormData();
  body.set('file', file);
  if (password) body.set('password', password);
  body.set('enable_llm_correction', String(Boolean(options?.enableLlmCorrection)));
  body.set('enable_handwriting_table_assist', String(Boolean(options?.enableHandwritingTableAssist)));
  body.set('enable_stamp_removal', String(options?.enableStampRemoval !== false));
  body.set('ocr_engine', String(options?.ocrEngine || 'vl'));
  body.set('justify_text', String(Boolean(options?.justifyText)));
  if (options?.targetLanguage) {
    body.set('target_language', String(options.targetLanguage));
    body.set('source_language', String(options?.sourceLanguage || 'auto'));
  }

  const token = Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, '0')).join('');
  body.set('progress_token', token);
  const forceStopUrl = apiUrl(`/progress/${token}/stop?force=true`);
  const controller = new AbortController();
  let pollTimer;
  let stopAccepted = false;

  async function requestStop() {
    try {
      const reply = await fetch(forceStopUrl, {
        method: 'POST', signal: controller.signal,
      });
      stopAccepted = reply.ok;
    } catch {
      // Retry from the polling loop while the active file is still present.
    }
  }

  function handlePageUnload() {
    stopAccepted = true;
    try {
      if (typeof navigator !== 'undefined' && typeof navigator.sendBeacon === 'function') {
        if (navigator.sendBeacon(forceStopUrl, '')) return;
      }
    } catch {
      // Fall back to keepalive POST below.
    }
    try {
      fetch(forceStopUrl, { method: 'POST', keepalive: true }).catch(() => {});
    } catch {
      // Ignore best-effort teardown errors.
    }
  }

  async function poll() {
    try {
      if (stopSignal.aborted && !stopAccepted) await requestStop();
      const reply = await fetch(apiUrl(`/progress/${token}`), { signal: controller.signal, cache: 'no-store' });
      if (reply.ok) {
        const progress = await reply.json();
        if (!controller.signal.aborted) onProgress(progress);
      }
    } catch {
      // The extraction response remains authoritative during temporary polling failures.
    } finally {
      if (!controller.signal.aborted) pollTimer = window.setTimeout(poll, 200);
    }
  }

  let response;
  stopSignal.addEventListener('abort', requestStop, { once: true });
  if (typeof window !== 'undefined') {
    window.addEventListener('pagehide', handlePageUnload);
    window.addEventListener('beforeunload', handlePageUnload);
  }
  try {
    pollTimer = window.setTimeout(poll, 100);
    response = await fetch(apiUrl('/extract'), { method: 'POST', body });
  } catch {
    throw new Error('Could not reach the OCR server. Check that the backend is running and try again.');
  } finally {
    stopSignal.removeEventListener('abort', requestStop);
    if (typeof window !== 'undefined') {
      window.removeEventListener('pagehide', handlePageUnload);
      window.removeEventListener('beforeunload', handlePageUnload);
    }
    window.clearTimeout(pollTimer);
    controller.abort();
  }
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    const message = typeof data?.detail === 'string' ? data.detail
      : 'The server could not complete the request. Check the backend terminal and try again.';
    const reference = data?.request_id || response.headers.get('X-Request-ID');
    throw new Error(reference ? `${message} (Request ${reference})` : message);
  }
  if (!['success', 'skipped', 'stopped'].includes(data.status)) {
    throw new Error('The OCR server returned an unexpected response.');
  }
  return data;
}

export async function translateExtraction({ extractionId, targetLanguage, sourceLanguage = 'auto' }, signal) {
  let response;
  try {
    response = await fetch(apiUrl('/translate'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        extraction_id: extractionId,
        target_language: targetLanguage,
        source_language: sourceLanguage || 'auto',
      }),
      signal,
    });
  } catch (err) {
    if (err?.name === 'AbortError') throw err;
    throw new Error('Could not reach the translation endpoint. Check that the backend is running.');
  }
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    const message = typeof data?.detail === 'string' ? data.detail
      : 'Translation failed. Check installed offline translation models.';
    const reference = data?.request_id || response.headers.get('X-Request-ID');
    throw new Error(reference ? `${message} (Request ${reference})` : message);
  }
  return data;
}

export async function savePageText({ extractionId, pageNumber, text, viewMode = 'original' }, signal) {
  let response;
  try {
    response = await fetch(
      apiUrl(`/extractions/${encodeURIComponent(extractionId)}/pages/${encodeURIComponent(pageNumber)}/text`),
      {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, view_mode: viewMode }),
        signal,
      },
    );
  } catch (err) {
    if (err?.name === 'AbortError') throw err;
    throw new Error('Could not reach the backend to save your edits.');
  }
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    const err = new Error(
      response.status === 404 || response.status === 405
        ? 'Restart the backend server to save edits into Word/PDF exports.'
        : (typeof data?.detail === 'string' ? data.detail : 'Could not save text edits.'),
    );
    err.status = response.status;
    throw err;
  }
  return data;
}

export async function updateExtractionFormat({ extractionId, justifyText, targetLanguage = null }, signal) {
  let response;
  try {
    response = await fetch(
      apiUrl(`/extractions/${encodeURIComponent(extractionId)}/format`),
      {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          justify_text: Boolean(justifyText),
          ...(targetLanguage ? { target_language: targetLanguage } : {}),
        }),
        signal,
      },
    );
  } catch (err) {
    if (err?.name === 'AbortError') throw err;
    throw new Error('Could not reach the backend to update export alignment.');
  }
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    const err = new Error(
      response.status === 404 || response.status === 405
        ? 'Restart the backend server to apply Justify to Word/PDF exports.'
        : (typeof data?.detail === 'string' ? data.detail : 'Could not update export alignment.'),
    );
    err.status = response.status;
    throw err;
  }
  return data;
}
