const configuredBase = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/+$/, '');
const apiPrefix = configuredBase || (/^\/workspace(?:\/|$)/.test(window.location.pathname) ? '' : '/api');

export const apiUrl = (path) => `${apiPrefix}${path.startsWith('/') ? path : `/${path}`}`;

export async function readHealth(signal) {
  const response = await fetch(apiUrl('/health'), { signal, cache: 'no-store' });
  const data = await response.json();
  if (data.status !== 'healthy' && data.status !== 'degraded') {
    throw new Error('Extraction server unavailable');
  }
  return data;

}

export async function extractPdf(file, password) {
  const body = new FormData();
  body.set('file', file);
  if (password) body.set('password', password);

  let response;
  try {
    response = await fetch(apiUrl('/extract'), { method: 'POST', body });
  } catch {
    throw new Error('Could not reach the OCR server. Check that the backend is running and try again.');
  }
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    const message = typeof data?.detail === 'string' ? data.detail
      : 'The server could not complete the request. Check the backend terminal and try again.';
    const reference = data?.request_id || response.headers.get('X-Request-ID');
    throw new Error(reference ? `${message} (Request ${reference})` : message);
  }
  if (data.status !== 'success' && data.status !== 'skipped') {
    throw new Error('The OCR server returned an unexpected response.');
  }
  return data;
}
