import { useEffect, useRef, useState } from 'react';
import {
  Alert, Box, Button, Chip, CircularProgress, Dialog, DialogContent, DialogTitle,
  IconButton, InputAdornment, LinearProgress, MenuItem, Paper, Tab, Tabs,
  TextField, Tooltip, Typography,
} from '@mui/material';
import ArrowDownwardRounded from '@mui/icons-material/ArrowDownwardRounded';
import ArrowForwardRounded from '@mui/icons-material/ArrowForwardRounded';
import AutoAwesomeRounded from '@mui/icons-material/AutoAwesomeRounded';
import CheckCircleOutlineRounded from '@mui/icons-material/CheckCircleOutlineRounded';
import CloseRounded from '@mui/icons-material/CloseRounded';
import CloudUploadOutlined from '@mui/icons-material/CloudUploadOutlined';
import ContentCopyRounded from '@mui/icons-material/ContentCopyRounded';
import DescriptionOutlined from '@mui/icons-material/DescriptionOutlined';
import DownloadRounded from '@mui/icons-material/DownloadRounded';
import FolderOpenOutlined from '@mui/icons-material/FolderOpenOutlined';
import ImageOutlined from '@mui/icons-material/ImageOutlined';
import InsertDriveFileOutlined from '@mui/icons-material/InsertDriveFileOutlined';
import LockOutlined from '@mui/icons-material/LockOutlined';
import PictureAsPdfOutlined from '@mui/icons-material/PictureAsPdfOutlined';
import RefreshRounded from '@mui/icons-material/RefreshRounded';
import StopRounded from '@mui/icons-material/StopRounded';
import TableChartOutlined from '@mui/icons-material/TableChartOutlined';
import TextSnippetOutlined from '@mui/icons-material/TextSnippetOutlined';
import VisibilityOffOutlined from '@mui/icons-material/VisibilityOffOutlined';
import VisibilityOutlined from '@mui/icons-material/VisibilityOutlined';
import { apiUrl, extractPdf, inspectPdf, readHealth } from './api';

import { finishCompletionSound, prepareCompletionSound } from './completionSound';
import { droppedFiles, pickedFiles } from './selection';

const number = new Intl.NumberFormat();
function formatDuration(seconds) {
  const wholeSeconds = Math.max(0, Math.floor(seconds));
  return `${Math.floor(wholeSeconds / 60)}:${String(wholeSeconds % 60).padStart(2, '0')}`;
}
const exportIcons = { Word: DescriptionOutlined, PDF: PictureAsPdfOutlined };
const SUPPORTED_INPUT_RE = /\.(pdf|png|jpe?g|webp|bmp|tiff?)$/i;
const IMAGE_INPUT_RE = /\.(png|jpe?g|webp|bmp|tiff?)$/i;

function FileSize({ size }) {
  return size >= 1048576 ? `${(size / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(size / 1024))} KB`;
}

function ExportList({ downloads }) {
  return downloads.length ? <div className="export-list">
    {downloads.map(({ kind, filename, path }) => {
      const Icon = exportIcons[kind] || InsertDriveFileOutlined;
      return <div className="export-row" key={path}>
        <span className="small-icon"><Icon fontSize="small" /></span>
        <div className="row-label"><strong>{kind}</strong><span>{filename}</span></div>
        <Button component="a" href={apiUrl(path)} aria-label={`Download ${filename}`}
          size="small" startIcon={<DownloadRounded />}>Download</Button>
      </div>;
    })}
  </div> : <div className="empty-pane">No downloadable files were returned.</div>;
}

function Results({ result }) {
  const [tab, setTab] = useState('text');
  const [page, setPage] = useState('all');
  const [copyStatus, setCopyStatus] = useState('');
  const pages = result.document?.pages || [];
  const visible = page === 'all' ? pages : pages.filter((item) => item.page_number === page);
  const textPages = visible.map((item) => ({
    page: item.page_number,
    text: (item.regions || []).filter((region) => region.type !== 'table' && region.content?.trim())
      .map((region) => region.content).join('\n\n'),
  }));
  const tables = visible.flatMap((item) => (item.regions || [])
    .filter((region) => region.type === 'table').map((region) => ({ page: item.page_number, region })));
  const emptyPages = result.diagnostics?.empty_pages || [];
  const total = result.summary?.timings?.total_api_seconds;
  const metrics = [
    ['Pages', number.format(result.summary?.page_count ?? pages.length)],
    ['Regions', number.format(result.summary?.region_count ?? 0)],
    ['Tables', number.format(result.summary?.table_count ?? 0)],
    ['Runtime (m:ss)', typeof total === 'number' ? formatDuration(total) : '—'],
  ];

  async function copyText() {
    try {
      await navigator.clipboard.writeText(textPages.filter((item) => item.text)
        .map((item) => page === 'all' && pages.length > 1 ? `Page ${item.page}\n${item.text}` : item.text).join('\n\n'));
      setCopyStatus('Text copied.');
    } catch {
      setCopyStatus('Could not copy text. You can select it manually or download the Word or PDF report.');
    }
  }

  return <>
    <div className="result-summary">
      <span className="success-icon"><CheckCircleOutlineRounded /></span>
      <div className="row-label"><strong>Extraction complete</strong><span>{result.filename}</span></div>
    </div>
    {result.request_id && <Typography variant="caption" color="text.secondary" display="block" sx={{ mt: 1 }}>
      Request {result.request_id}
    </Typography>}
    {emptyPages.length > 0 && <Alert severity="warning" sx={{ mt: 1.5 }}>
      No content was extracted from {emptyPages.length === 1 ? 'page' : 'pages'} {emptyPages.join(', ')}.
    </Alert>}
    <div className="metrics">{metrics.map(([label, value]) => <div key={label}><strong>{value}</strong><span>{label}</span></div>)}</div>
    <Tabs value={tab} onChange={(_, value) => { setTab(value); setCopyStatus(''); }} aria-label="Extraction results"
      variant="scrollable" scrollButtons="auto">
      <Tab label="Text" value="text" id="tab-text" aria-controls="result-panel" />
      <Tab label="Tables" value="tables" id="tab-tables" aria-controls="result-panel" />
      <Tab label="Exports" value="exports" id="tab-exports" aria-controls="result-panel" />
    </Tabs>
    <div id="result-panel" role="tabpanel" aria-labelledby={`tab-${tab}`}>
      {tab !== 'exports' && <div className="result-toolbar">
        <TextField select size="small" label="Pages" value={page}
          onChange={(event) => { setPage(event.target.value); setCopyStatus(''); }} sx={{ minWidth: 126 }}>
          <MenuItem value="all">All pages</MenuItem>
          {pages.map((item) => <MenuItem key={item.page_number} value={item.page_number}>Page {item.page_number}</MenuItem>)}
        </TextField>
        {tab === 'text' && <Button size="small" startIcon={<ContentCopyRounded />}
          disabled={!textPages.some((item) => item.text)} onClick={copyText}>Copy text</Button>}
      </div>}
      {copyStatus && <Typography className="copy-message" variant="caption" role="status">{copyStatus}</Typography>}
      {tab === 'text' && <div className="result-scroll">
        {textPages.length ? textPages.map((item) => <article className="text-page" key={item.page}>
          <h3>Page {item.page}</h3>
          <p>{item.text || 'No text regions on this page.'}</p>
        </article>) : <div className="empty-pane">No pages were returned.</div>}
      </div>}
      {tab === 'tables' && <div className="result-scroll">
        {tables.length ? tables.map(({ page: pageNumber, region }, index) => <article className="text-page" key={`${pageNumber}-${index}`}>
          <h3>Page {pageNumber} · Table {index + 1}</h3>
          <div className="table-scroll">{region.table_data?.length
            ? <table aria-label={`Page ${pageNumber}, table ${index + 1}`}><tbody>
              {region.table_data.map((row, rowIndex) => <tr key={rowIndex}>{row.map((cell, cellIndex) =>
                rowIndex === 0 ? <th key={cellIndex} scope="col">{cell}</th> : <td key={cellIndex}>{cell}</td>)}</tr>)}
            </tbody></table> : <p>{region.content || 'No table cells were returned.'}</p>}</div>
        </article>) : <div className="empty-pane">No tables detected on the selected pages.</div>}
      </div>}
      {tab === 'exports' && <ExportList downloads={(result.downloads || [])
        .filter((item) => /\.(docx|pdf)$/i.test(item.filename))} />}
    </div>
  </>;
}

export default function App() {
  const [health, setHealth] = useState({ status: 'checking' });
  const [refresh, setRefresh] = useState(0);
  const [selection, setSelection] = useState([]);
  const [hasSelection, setHasSelection] = useState(false);
  const [ignored, setIgnored] = useState(0);
  const [results, setResults] = useState([]);
  const [resultIndex, setResultIndex] = useState(0);
  const [progress, setProgress] = useState(null);
  const [elapsed, setElapsed] = useState(0);
  const [password, setPassword] = useState('');
  const [reveal, setReveal] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [previewUrl, setPreviewUrl] = useState(null);
  const input = useRef(null);
  const inspection = useRef(null);
  const result = results[resultIndex];
  const pageTotal = selection.reduce((sum, item) => sum + (item.pages || 0), 0);
  const hasUnknownCounts = selection.some((item) => !item.pages);
  const passwordField = useRef(null);
  const dragDepth = useRef(0);
  const submitLock = useRef(false);
  const stopController = useRef(null);

  useEffect(() => {
    let active = true;
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 5000);
    readHealth(controller.signal)
      .then((data) => {
        if (active) setHealth({
          status: data.status === 'healthy' ? 'connected' : 'degraded',
        });
      })
      .catch(() => { if (active) setHealth({ status: 'offline' }); })
      .finally(() => window.clearTimeout(timeout));
    return () => { active = false; window.clearTimeout(timeout); controller.abort(); };
  }, [refresh]);

  useEffect(() => () => { if (previewUrl) URL.revokeObjectURL(previewUrl.url); }, [previewUrl]);

  useEffect(() => () => inspection.current?.abort(), []);

  async function selectFiles(entries) {
    if (submitLock.current) return;
    inspection.current?.abort();
    const controller = new AbortController();
    inspection.current = controller;
    const pdfs = entries.filter(({ file }) => SUPPORTED_INPUT_RE.test(file.name) && file.size > 0)
      .map((item, id) => ({ ...item, id, isImage: IMAGE_INPUT_RE.test(item.file.name), pending: true }));
    setSelection(pdfs);
    setHasSelection(entries.length > 0);
    setIgnored(entries.length - pdfs.length);
    setPassword('');
    setReveal(false);
    setResults([]);
    setResultIndex(0);
    setProgress(null);
    setError('');
    setNotice('');

    let cursor = 0;
    async function inspectQueue() {
      while (!controller.signal.aborted && cursor < pdfs.length) {
        const item = pdfs[cursor++];
        let metadata = {};
        try {
          const data = await inspectPdf(item.file, controller.signal);
          metadata = { pages: data.page_count, protected: data.password_protected };
        } catch {
          // Counts are optional. The extraction endpoint validates the PDF itself.
        }
        if (!controller.signal.aborted) {
          setSelection((current) => current.map((entry) => entry.id === item.id
            ? { ...entry, ...metadata, pending: false } : entry));
        }
      }
    }
    await Promise.all(Array.from({ length: Math.min(3, pdfs.length) }, inspectQueue));
  }

  function handleDrop(event) {
    event.preventDefault();
    dragDepth.current = 0;
    setDragging(false);
    if (submitLock.current) return;
    const files = droppedFiles(event.dataTransfer);
    if (files.length) selectFiles(files);
    else setError('Choose PDF or image files using Browse files.');
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (!selection.length || submitLock.current) return;
    submitLock.current = true;
    const stop = new AbortController();
    stopController.current = stop;
    const sound = prepareCompletionSound();
    setBusy(true);
    setError('');
    setNotice('');
    setResults([]);
    setResultIndex(0);
    setElapsed(0);
    const started = performance.now();
    const timer = window.setInterval(() => setElapsed((performance.now() - started) / 1000), 250);
    const completed = [];
    const issues = [];
    const runPageTotal = hasUnknownCounts ? null : pageTotal;
    const totalWork = runPageTotal ?? selection.length;
    let completedWork = 0;
    let shownPercent = 0;
    let extractedPages = 0;
    let focusPassword = false;
    let serverStopped = false;

    try {
      for (const [index, item] of selection.entries()) {
        if (stop.signal.aborted) break;
        const prefix = `File ${index + 1}/${selection.length} · ${item.path}`;
        const fileWork = runPageTotal === null ? 1 : item.pages;
        setProgress({
          value: shownPercent,
          detail: `${prefix} · Uploading`, extracted: extractedPages, total: runPageTotal,
        });
        try {
          const response = await extractPdf(item.file, password, (event) => {
            const total = event.total_pages || item.pages || 0;
            const current = Math.max(0, Math.min(event.completed_pages || 0, total));
            const fraction = Math.min(0.99, Math.max(0, event.fraction ?? 0));
            const detail = {
              opening: 'Opening PDF', waiting: 'Waiting for OCR', reading: 'Reading PDF pages',
              extracting: `${current}/${total} pages processed`, layout: 'Organizing extracted content',
              exporting: 'Building Word and PDF', finalizing: 'Final checks',
            }[event.phase] || 'Processing PDF';
            shownPercent = Math.max(shownPercent,
              Math.min(99, Math.floor(100 * (completedWork + fraction * fileWork) / totalWork)));
            setProgress({
              value: shownPercent, detail: `${prefix} · ${detail}`,
              extracted: extractedPages + current, total: runPageTotal,
            });
          }, stop.signal);
          if (response.status === 'stopped') {
            serverStopped = true;
            break;
          }
          if (response.status === 'skipped') {
            focusPassword = true;
            issues.push(`${item.path}: ${response.reason === 'incorrect_password' ? 'Incorrect password' : 'Password required'}`);
          } else {
            completed.push({ ...response, selectionPath: item.path });
            completedWork += fileWork;
            shownPercent = Math.max(shownPercent, Math.min(99, Math.floor(100 * completedWork / totalWork)));
            const pages = response.summary?.page_count ?? item.pages ?? 0;
            extractedPages += pages;
            if (pages) setSelection((current) => current.map((entry) => entry.id === item.id
              ? { ...entry, pages, pending: false } : entry));
            setResults([...completed]);
          }
        } catch (exception) {
          issues.push(`${item.path}: ${exception.message}`);
        }
      }
      const stopped = serverStopped || (stop.signal.aborted && completed.length < selection.length);
      setProgress({
        value: stopped || issues.length ? shownPercent : 100,
        stopped,
        attention: issues.length > 0,
        detail: stopped ? `Extraction stopped · ${completed.length}/${selection.length} files saved`
          : focusPassword && !completed.length && selection.length === 1
          ? 'Password required or incorrect'
          : `${completed.length}/${selection.length} files extracted${issues.length ? ` · ${issues.length} need attention` : ''}`,
        extracted: extractedPages, total: runPageTotal,
      });
      if (issues.length) setNotice(issues.join('\n'));
      if (!focusPassword) {
        setPassword('');
        setReveal(false);
      }
    } finally {
      finishCompletionSound(sound, completed.length === selection.length && issues.length === 0);
      window.clearInterval(timer);
      setElapsed((performance.now() - started) / 1000);
      submitLock.current = false;
      stopController.current = null;
      setStopping(false);
      setBusy(false);
      setRefresh((value) => value + 1);
      if (focusPassword) requestAnimationFrame(() => passwordField.current?.focus());
    }
  }

  function stopExtraction() {
    if (!stopController.current || stopController.current.signal.aborted) return;
    setStopping(true);
    stopController.current.abort();
  }

  const healthLabel = { checking: 'Checking server', offline: 'Server offline', connected: 'Server connected', degraded: 'Server needs attention' }[health.status];

  return <div className="shell">
    <main className="workspace">
      <section className="hero" aria-labelledby="workspace-title">
        <div className="hero-content">
          <div className="hero-meta">
            <span className="hero-kicker"><AutoAwesomeRounded sx={{ fontSize: 16 }} /> PaddleOCR-VL 1.5</span>
            <div className="server-status">
              <span className={`status-dot ${health.status}`} />
              <span aria-live="polite">{healthLabel}</span>
              <Tooltip title="Check backend connection"><IconButton size="small" aria-label="Check backend connection"
                onClick={() => { setHealth({ status: 'checking' }); setRefresh((value) => value + 1); }}>
                <RefreshRounded fontSize="small" />
              </IconButton></Tooltip>
            </div>
          </div>
          <h1 id="workspace-title">Extract text and tables from PDFs &amp; images</h1>
          <p>Upload a digital PDF, scanned PDF, or document image, review the results by page, and download the files you need.</p>
        </div>
        <div className="hero-illustration" aria-hidden="true">
          <div className="illustration-sheet sheet-back" />
          <div className="illustration-sheet sheet-front">
            <span className="illustration-icon"><PictureAsPdfOutlined /></span>
            <i /><i /><i /><div className="illustration-grid"><span/><span/><span/><span/><span/><span/></div>
          </div>
          <span className="scan-line" /><span className="illustration-check"><CheckCircleOutlineRounded /></span>
        </div>
      </section>

      <div className="workspace-grid">
        <Paper component="section" className="panel upload-panel" aria-labelledby="upload-title">
          <div className="panel-heading">
            <span className="section-icon"><CloudUploadOutlined /></span>
            <div><h2 id="upload-title">Upload document</h2><p>Select one or more PDF or image files.</p></div>
          </div>
          <form className="upload-form" onSubmit={handleSubmit}>
            <div className="upload-fields">
              <input hidden ref={input} type="file" accept=".pdf,.png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff,application/pdf,image/*" multiple
                onChange={(event) => { selectFiles(pickedFiles(event.target.files)); event.target.value = ''; }} />
              <div className={`dropzone ${dragging ? 'dragging' : ''}`}
                onDragEnter={(event) => { event.preventDefault(); dragDepth.current += 1; if (!busy) setDragging(true); }}
                onDragLeave={(event) => { event.preventDefault(); dragDepth.current -= 1; if (dragDepth.current <= 0) setDragging(false); }}
                onDragOver={(event) => event.preventDefault()} onDrop={handleDrop}>
                <div className="file-symbol"><PictureAsPdfOutlined /></div>
                <strong>Drop PDF or image files here</strong>
                <div className="picker-buttons">
                  <Button type="button" variant="outlined" disabled={busy} onClick={() => input.current?.click()}>Browse files</Button>
                </div>
              </div>
              {hasSelection && <div className="selection-summary">
                {selection.length > 0 && <div className="selection-list" aria-label="Selected files" tabIndex={0}>
                  {selection.map((item) => <div className="selected-file" key={item.id}>
                    <span className="small-icon">{item.isImage ? <ImageOutlined fontSize="small" /> : <PictureAsPdfOutlined fontSize="small" />}</span>
                    <div className="row-label"><strong title={item.path}>{item.path}</strong>
                      <span>{item.pending ? 'Inspecting file…' : <>
                        <FileSize size={item.file.size} />{item.protected ? ' · Password protected' : ''}
                      </>}</span>
                    </div>
                    {item.pages > 0 && <span className="page-count">{number.format(item.pages)} {item.pages === 1 ? 'page' : 'pages'}</span>}
                    <Tooltip title={item.isImage ? 'Preview image' : 'Preview PDF'}><IconButton size="small" aria-label={`Preview ${item.path}`}
                      onClick={() => setPreviewUrl({
                        url: URL.createObjectURL(item.isImage ? item.file : item.file.slice(0, item.file.size, 'application/pdf')),
                        name: item.path,
                        isImage: item.isImage,
                      })}>
                      <VisibilityOutlined fontSize="small" />
                    </IconButton></Tooltip>
                  </div>)}
                </div>}
                <div className="selection-actions">
                  <Typography variant="caption" color="text.secondary">{ignored ? `${ignored} unsupported or empty items ignored` : ''}</Typography>
                  <Button type="button" size="small" disabled={busy} onClick={() => selectFiles([])}>Clear selection</Button>
                </div>
                {!selection.length && <Alert severity="info" className="selection-note">
                  Choose a non-empty PDF or image file to continue.
                </Alert>}
              </div>}
              <TextField className="password-field" fullWidth size="small" label="PDF password (optional)" type={reveal ? 'text' : 'password'}
                value={password} onChange={(event) => setPassword(event.target.value)} autoComplete="off"
                inputRef={passwordField} disabled={busy}
                slotProps={{ input: {
                  startAdornment: <InputAdornment position="start"><LockOutlined fontSize="small" /></InputAdornment>,
                  endAdornment: <InputAdornment position="end"><IconButton size="small" edge="end" disabled={busy}
                    aria-label={reveal ? 'Hide password' : 'Show password'} onClick={() => setReveal((value) => !value)}>
                    {reveal ? <VisibilityOffOutlined fontSize="small" /> : <VisibilityOutlined fontSize="small" />}
                  </IconButton></InputAdornment>,
                } }} />
              {notice && <Alert severity="warning" className="upload-notice" sx={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>{notice}</Alert>}
              {error && <Alert severity="error" className="upload-notice">{error}</Alert>}
            </div>
            <div className="upload-controls">
              {progress && <div className={`progress-card ${progress.stopped ? 'progress-stopped' : ''}`} aria-live="polite">
                <div><strong>{progress.value}%</strong><span>{formatDuration(elapsed)} elapsed</span></div>
                <LinearProgress variant="determinate" color={progress.attention || progress.stopped || stopping ? 'warning' : 'primary'} value={progress.value} aria-label="Extraction progress" aria-valuetext={progress.attention ? `Needs attention at ${progress.value}%` : undefined} />
                <div className="progress-detail"><span>{stopping ? 'Stopping after the current step…' : progress.detail}</span><span>{progress.extracted}{progress.total === null ? '' : ` / ${progress.total}`} pages</span></div>
              </div>}
              <div className="upload-action">
                <Button type="submit" variant="contained" fullWidth disabled={busy || !selection.length}
                  startIcon={busy ? <CircularProgress size={16} color="inherit" /> : <AutoAwesomeRounded />}
                  endIcon={busy ? undefined : <ArrowForwardRounded />} className="extract-button">
                  {busy ? stopping ? 'Stopping…' : 'Extracting…' : selection.length > 1 ? `Extract ${selection.length} files` : selection.length === 1 && selection[0].isImage ? 'Extract Image' : 'Extract File'}
                </Button>
                {busy && <Button type="button" variant="outlined" color="error" startIcon={<StopRounded />}
                  disabled={stopping} onClick={stopExtraction} className="stop-button">
                  {stopping ? 'Stop requested' : 'Stop extraction'}
                </Button>}
              </div>
            </div>
          </form>
        </Paper>

        <Paper component="section" className="panel results-panel" aria-labelledby="results-title" aria-busy={busy}>
          <div className="panel-heading">
            <span className="section-icon"><TextSnippetOutlined /></span>
            <div><h2 id="results-title">Extraction results</h2><p>Review content and download exports.</p></div>
          </div>
          {results.length > 1 && <TextField select fullWidth size="small" label="Processed file" value={resultIndex}
            onChange={(event) => setResultIndex(Number(event.target.value))} sx={{ mb: 1.5 }}>
            {results.map((item, index) => <MenuItem key={index} value={index}>{item.selectionPath}</MenuItem>)}
          </TextField>}
          {result && <div className="result-content" tabIndex={0} aria-label="Document results"><Results key={resultIndex} result={result} /></div>}
          {!result && <div className="result-empty">
            <div className="empty-symbol"><DescriptionOutlined /></div>
            <strong>{busy ? 'Processing your document' : progress?.stopped ? 'Extraction stopped' : progress?.attention ? 'Extraction needs attention' : 'Your results will appear here'}</strong>
            <p>{busy ? 'Extraction can take longer for scanned pages or images.'
              : progress?.stopped ? 'Select Extract to try again.' : progress?.attention ? 'Check the message in the upload panel, then try again.' : 'Extract a PDF or image to see its text, tables, and available downloads.'}</p>
            {!busy && <div className="format-list">
              <Chip size="small" icon={<TextSnippetOutlined />} label="Text" />
              <Chip size="small" icon={<TableChartOutlined />} label="Tables" />
              <Chip size="small" icon={<ArrowDownwardRounded />} label="Exports" />
            </div>}
          </div>}
        </Paper>
      </div>
    </main>

    <Dialog open={Boolean(previewUrl)} onClose={() => setPreviewUrl(null)} fullWidth maxWidth="md">
      <DialogTitle className="preview-title">
        <span>{previewUrl?.name || 'File preview'}</span>
        <IconButton aria-label="Close preview" onClick={() => setPreviewUrl(null)}><CloseRounded /></IconButton>
      </DialogTitle>
      <DialogContent dividers sx={{ p: 0 }}>
        {previewUrl && (previewUrl.isImage
          ? <Box component="img" src={previewUrl.url} alt={previewUrl.name || 'Image preview'}
            sx={{ maxWidth: '100%', maxHeight: '70vh', display: 'block', margin: '0 auto', p: 2 }} />
          : <Box component="iframe" src={previewUrl.url} title="PDF preview"
            sx={{ width: '100%', height: '70vh', border: 0, display: 'block' }} />)}
      </DialogContent>
    </Dialog>
  </div>;
}
