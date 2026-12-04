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
import CodeRounded from '@mui/icons-material/CodeRounded';
import ContentCopyRounded from '@mui/icons-material/ContentCopyRounded';
import DescriptionOutlined from '@mui/icons-material/DescriptionOutlined';
import DownloadRounded from '@mui/icons-material/DownloadRounded';
import FolderOpenOutlined from '@mui/icons-material/FolderOpenOutlined';
import GridOnRounded from '@mui/icons-material/GridOnRounded';
import ImageOutlined from '@mui/icons-material/ImageOutlined';
import InfoOutlined from '@mui/icons-material/InfoOutlined';
import InsertDriveFileOutlined from '@mui/icons-material/InsertDriveFileOutlined';
import LockOutlined from '@mui/icons-material/LockOutlined';
import PictureAsPdfOutlined from '@mui/icons-material/PictureAsPdfOutlined';
import RefreshRounded from '@mui/icons-material/RefreshRounded';
import TableChartOutlined from '@mui/icons-material/TableChartOutlined';
import TextSnippetOutlined from '@mui/icons-material/TextSnippetOutlined';
import VisibilityOffOutlined from '@mui/icons-material/VisibilityOffOutlined';
import VisibilityOutlined from '@mui/icons-material/VisibilityOutlined';
import { apiUrl, extractPdf, readHealth } from './api';

const number = new Intl.NumberFormat();
const exportIcons = { Text: TextSnippetOutlined, JSON: CodeRounded, Excel: GridOnRounded,
  Image: ImageOutlined, 'HTML gallery': FolderOpenOutlined };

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
    ['Runtime', typeof total === 'number' ? `${total.toFixed(1)} s` : '—'],
  ];

  async function copyText() {
    try {
      await navigator.clipboard.writeText(textPages.filter((item) => item.text)
        .map((item) => page === 'all' && pages.length > 1 ? `Page ${item.page}\n${item.text}` : item.text).join('\n\n'));
      setCopyStatus('Text copied.');
    } catch {
      setCopyStatus('Could not copy text. You can select it manually or download the text file.');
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
      {tab === 'exports' && <>
        <ExportList downloads={result.downloads || []} />
        {!!result.outputs?.screenshot_errors?.length && <Alert severity="warning" sx={{ mt: 1.5 }}>
          The server reported a screenshot error. Any generated images are listed above.
        </Alert>}
      </>}
    </div>
  </>;
}

export default function App() {
  const [health, setHealth] = useState({ status: 'checking' });
  const [refresh, setRefresh] = useState(0);
  const [file, setFile] = useState(null);
  const [password, setPassword] = useState('');
  const [reveal, setReveal] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [result, setResult] = useState(null);
  const [previewUrl, setPreviewUrl] = useState('');
  const input = useRef(null);
  const passwordField = useRef(null);
  const dragDepth = useRef(0);
  const submitLock = useRef(false);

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

  useEffect(() => () => { if (previewUrl) URL.revokeObjectURL(previewUrl); }, [previewUrl]);

  function selectFiles(files) {
    if (submitLock.current || !files.length) return;
    const selected = files[0];
    if (files.length !== 1 || !/\.pdf$/i.test(selected.name) || selected.size === 0) {
      setError(files.length !== 1 ? 'Choose one PDF at a time.' : 'Choose a non-empty PDF file.');
      return;
    }
    setFile(selected);
    setPassword('');
    setReveal(false);
    setResult(null);
    setError('');
    setNotice('');
  }

  function clearFile() {
    setFile(null);
    setPassword('');
    setReveal(false);
    setResult(null);
    setNotice('');
    setError('');
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (!file || submitLock.current) return;
    submitLock.current = true;
    setBusy(true);
    setError('');
    setNotice('');
    setResult(null);
    let focusPassword = false;
    try {
      const response = await extractPdf(file, password);
      if (response.status === 'skipped') {
        setNotice(response.reason === 'incorrect_password'
          ? 'That password didn’t unlock the PDF. Check it and try again.'
          : 'This PDF is password-protected. Enter its password to extract it.');
        focusPassword = true;
      } else {
        setResult(response);
        setPassword('');
        setReveal(false);
      }
    } catch (exception) {
      setError(exception.message);
    } finally {
      submitLock.current = false;
      setBusy(false);
      setRefresh((value) => value + 1);
      if (focusPassword) requestAnimationFrame(() => passwordField.current?.focus());
    }
  }

  const healthLabel = { checking: 'Checking server', offline: 'Server offline', connected: 'Server connected', degraded: 'Server needs attention' }[health.status];

  return <div className="shell">
    <header className="topbar">
      <div className="topbar-inner">
        <div className="brand"><span className="brand-icon"><DescriptionOutlined /></span><div>
          <strong>PDF Extractor</strong><span>Document workspace</span>
        </div></div>
        <div className="server-status">
          <span className={`status-dot ${health.status}`} />
          <span aria-live="polite">{healthLabel}</span>
          <Tooltip title="Check backend connection"><IconButton size="small" aria-label="Check backend connection"
            onClick={() => { setHealth({ status: 'checking' }); setRefresh((value) => value + 1); }}>
            <RefreshRounded fontSize="small" />
          </IconButton></Tooltip>
        </div>
      </div>
    </header>

    <main className="workspace">
      <section className="hero" aria-labelledby="workspace-title">
        <div className="hero-content">
          <span className="hero-kicker"><AutoAwesomeRounded sx={{ fontSize: 16 }} /> PaddleOCR-VL 1.5</span>
          <h1 id="workspace-title">Extract text and tables from PDFs</h1>
          <p>Upload a digital or scanned PDF, review the results by page, and download the files you need.</p>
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
        <Paper component="section" className="panel" aria-labelledby="upload-title">
          <div className="panel-heading">
            <span className="section-icon"><CloudUploadOutlined /></span>
            <div><h2 id="upload-title">Upload document</h2><p>Select one PDF to extract.</p></div>
          </div>
          <form onSubmit={handleSubmit}>
            <input hidden ref={input} type="file" accept=".pdf,application/pdf"
              onChange={(event) => { selectFiles(event.target.files); event.target.value = ''; }} />
            <div className={`dropzone ${dragging ? 'dragging' : ''}`}
              onDragEnter={(event) => { event.preventDefault(); dragDepth.current += 1; if (!busy) setDragging(true); }}
              onDragLeave={(event) => { event.preventDefault(); dragDepth.current -= 1; if (dragDepth.current <= 0) setDragging(false); }}
              onDragOver={(event) => event.preventDefault()}
              onDrop={(event) => { event.preventDefault(); dragDepth.current = 0; setDragging(false); selectFiles(event.dataTransfer.files); }}>
              <div className="file-symbol"><PictureAsPdfOutlined /></div>
              <strong>{file ? 'Replace PDF' : 'Drag and drop a PDF here'}</strong>
              <span>or select a file from your device</span>
              <Button type="button" variant="outlined" startIcon={<FolderOpenOutlined />}
                disabled={busy} onClick={() => input.current?.click()}>Browse files</Button>
            </div>
            {file && <div className="selected-file">
              <span className="small-icon"><PictureAsPdfOutlined fontSize="small" /></span>
              <div className="row-label"><strong title={file.name}>{file.name}</strong><span><FileSize size={file.size} /></span></div>
              <Tooltip title="Preview PDF"><span><IconButton size="small" disabled={busy} aria-label="Preview PDF"
                onClick={() => setPreviewUrl(URL.createObjectURL(file.slice(0, file.size, 'application/pdf')))}><VisibilityOutlined fontSize="small" /></IconButton></span></Tooltip>
              <Tooltip title="Remove PDF"><span><IconButton size="small" disabled={busy} aria-label="Remove PDF"
                onClick={clearFile}><CloseRounded fontSize="small" /></IconButton></span></Tooltip>
            </div>}
            <TextField fullWidth size="small" label="PDF password (optional)" type={reveal ? 'text' : 'password'}
              value={password} onChange={(event) => setPassword(event.target.value)} autoComplete="off"
              inputRef={passwordField} disabled={busy} helperText="Enter a password only if the PDF is protected."
              slotProps={{ input: {
                startAdornment: <InputAdornment position="start"><LockOutlined fontSize="small" /></InputAdornment>,
                endAdornment: <InputAdornment position="end"><IconButton size="small" edge="end" disabled={busy}
                  aria-label={reveal ? 'Hide password' : 'Show password'} onClick={() => setReveal((value) => !value)}>
                  {reveal ? <VisibilityOffOutlined fontSize="small" /> : <VisibilityOutlined fontSize="small" />}
                </IconButton></InputAdornment>,
              } }} sx={{ mt: 2.5 }} />
            {notice && <Alert severity="warning" sx={{ mt: 2 }}>{notice}</Alert>}
            {error && <Alert severity="error" sx={{ mt: 2 }}>{error}</Alert>}
            <Button type="submit" variant="contained" fullWidth disabled={busy || !file}
              startIcon={busy ? <CircularProgress size={16} color="inherit" /> : <AutoAwesomeRounded />}
              endIcon={busy ? undefined : <ArrowForwardRounded />} sx={{ mt: 2.5, py: 1.25 }}>
              {busy ? 'Extracting PDF…' : 'Extract PDF'}
            </Button>
          </form>
        </Paper>

        <Paper component="section" className="panel results-panel" aria-labelledby="results-title" aria-busy={busy}>
          <div className="panel-heading">
            <span className="section-icon"><TextSnippetOutlined /></span>
            <div><h2 id="results-title">Extraction results</h2><p>Review content and download exports.</p></div>
          </div>
          {result && <Results result={result} />}
          {!result && <div className="result-empty">
            <div className="empty-symbol"><DescriptionOutlined /></div>
            <strong>{busy ? 'Processing your document' : 'Your results will appear here'}</strong>
            <p>{busy ? 'Extraction can take longer for scanned or multi-page PDFs.'
              : 'Extract a PDF to see its text, tables, and available downloads.'}</p>
            {busy && <LinearProgress aria-label="Extracting PDF" sx={{ mt: 2.5, width: 'min(240px, 85%)', borderRadius: 5 }} />}
            {!busy && <div className="format-list">
              <Chip size="small" icon={<TextSnippetOutlined />} label="Text" />
              <Chip size="small" icon={<TableChartOutlined />} label="Tables" />
              <Chip size="small" icon={<ArrowDownwardRounded />} label="Exports" />
            </div>}
          </div>}
        </Paper>
      </div>
      <footer className="workspace-footer">
        <span><InfoOutlined fontSize="inherit" /> Export files are saved by the OCR server.</span>
        <Button component="a" href={apiUrl('/docs')} target="_blank" rel="noreferrer" size="small" endIcon={<ArrowForwardRounded />}>API docs</Button>
      </footer>
    </main>

    <Dialog open={Boolean(previewUrl)} onClose={() => setPreviewUrl('')} fullWidth maxWidth="md">
      <DialogTitle className="preview-title">
        <span>{file?.name || 'PDF preview'}</span>
        <IconButton aria-label="Close preview" onClick={() => setPreviewUrl('')}><CloseRounded /></IconButton>
      </DialogTitle>
      <DialogContent dividers sx={{ p: 0 }}>
        {previewUrl && <Box component="iframe" src={previewUrl} title="PDF preview"
          sx={{ width: '100%', height: '70vh', border: 0, display: 'block' }} />}
      </DialogContent>
    </Dialog>
  </div>;
}
