import { useEffect, useRef, useState } from 'react';
import {
  Alert, Box, Button, ButtonBase, Chip, CircularProgress, Dialog, DialogContent, DialogTitle,
  FormControlLabel, IconButton, InputAdornment, LinearProgress, MenuItem, Paper,
  Switch, Tab, Tabs, TextField, ToggleButton, ToggleButtonGroup, Tooltip, Typography,
} from '@mui/material';
import ArrowDownwardRounded from '@mui/icons-material/ArrowDownwardRounded';
import ArrowForwardRounded from '@mui/icons-material/ArrowForwardRounded';
import AutoAwesomeRounded from '@mui/icons-material/AutoAwesomeRounded';
import CheckCircleOutlineRounded from '@mui/icons-material/CheckCircleOutlineRounded';
import CloseRounded from '@mui/icons-material/CloseRounded';
import CloudUploadOutlined from '@mui/icons-material/CloudUploadOutlined';
import ContentCopyRounded from '@mui/icons-material/ContentCopyRounded';
import DarkModeRounded from '@mui/icons-material/DarkModeRounded';
import DescriptionOutlined from '@mui/icons-material/DescriptionOutlined';
import DownloadRounded from '@mui/icons-material/DownloadRounded';
import FitScreenRounded from '@mui/icons-material/FitScreenRounded';
import ImageOutlined from '@mui/icons-material/ImageOutlined';
import InsertDriveFileOutlined from '@mui/icons-material/InsertDriveFileOutlined';
import LightModeRounded from '@mui/icons-material/LightModeRounded';
import LockOutlined from '@mui/icons-material/LockOutlined';
import PictureAsPdfOutlined from '@mui/icons-material/PictureAsPdfOutlined';
import RefreshRounded from '@mui/icons-material/RefreshRounded';
import StopRounded from '@mui/icons-material/StopRounded';
import TableChartOutlined from '@mui/icons-material/TableChartOutlined';
import TextSnippetOutlined from '@mui/icons-material/TextSnippetOutlined';
import TranslateRounded from '@mui/icons-material/TranslateRounded';
import VisibilityOffOutlined from '@mui/icons-material/VisibilityOffOutlined';
import VisibilityOutlined from '@mui/icons-material/VisibilityOutlined';
import ZoomInRounded from '@mui/icons-material/ZoomInRounded';
import ZoomOutRounded from '@mui/icons-material/ZoomOutRounded';
import { apiUrl, extractPdf, inspectPdf, listExtractions, loadExtraction, preprocessPreview, readActiveProgress, readHealth, readLanguages, readProgress, stopProgress, translateExtraction } from './api';

import { finishCompletionSound, prepareCompletionSound } from './completionSound';
import { droppedFiles, pickedFiles } from './selection';

const number = new Intl.NumberFormat();
function formatDuration(seconds) {
  const wholeSeconds = Math.max(0, Math.floor(seconds));
  const hours = Math.floor(wholeSeconds / 3600);
  const minutes = Math.floor((wholeSeconds % 3600) / 60);
  const secs = wholeSeconds % 60;
  if (hours > 0) {
    return `${hours}:${String(minutes).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
  }
  return `${minutes}:${String(secs).padStart(2, '0')}`;
}
const exportIcons = {
  Word: DescriptionOutlined,
  PDF: PictureAsPdfOutlined,
  Excel: TableChartOutlined,
};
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

function Results({ result, languageCatalog, onTranslated }) {
  const [tab, setTab] = useState('text');
  const [page, setPage] = useState('all');
  const [copyStatus, setCopyStatus] = useState('');
  const sourceOptions = languageCatalog?.source_languages || [{ code: 'auto', name: 'Auto-detect' }];
  const targetOptions = languageCatalog?.target_languages || [];
  const hasTranslation = Boolean(result.translation?.target_language);
  const [viewMode, setViewMode] = useState(hasTranslation ? 'translated' : 'original');
  const [postSource, setPostSource] = useState('auto');
  const [postTarget, setPostTarget] = useState(() => targetOptions[0]?.code || '');
  const [translating, setTranslating] = useState(false);
  const [translateError, setTranslateError] = useState('');

  useEffect(() => {
    setViewMode(result.translation?.target_language ? 'translated' : 'original');
  }, [result.translation?.target_language]);

  useEffect(() => {
    if (!postTarget && targetOptions.length > 0) {
      setPostTarget(targetOptions[0].code);
    }
  }, [postTarget, targetOptions]);

  const showOriginal = hasTranslation && viewMode === 'original';
  const pages = result.document?.pages || [];
  const visible = page === 'all' ? pages : pages.filter((item) => item.page_number === page);
  const textPages = visible.map((item) => ({
    page: item.page_number,
    text: (item.regions || [])
      .filter((region) => {
        if (region.type === 'table') return false;
        const raw = String((showOriginal ? (region.original_content ?? region.content) : region.content) || '').trim();
        if (!raw) return false;
        if (region.type === 'figure' && (raw === '[IMAGE]' || !raw.replace(/<[^>]+>/g, '').trim())) return false;
        return true;
      })
      .map((region) => (showOriginal ? (region.original_content ?? region.content) : region.content) || '')
      .filter((txt) => txt.trim())
      .join('\n\n'),
  }));
  const tables = visible.flatMap((item) => (item.regions || [])
    .filter((region) => region.type === 'table').map((region) => ({
      page: item.page_number,
      rows: showOriginal ? (region.original_table_data ?? region.table_data) : region.table_data,
      fallbackText: showOriginal ? (region.original_content ?? region.content) : region.content,
      ocrOriginalRows: (!hasTranslation || showOriginal) ? region.ocr_original_table_data : null,
      reviewCells: (!hasTranslation || showOriginal) ? (region.ocr_review_cells || []) : [],
      alternativeRows: (!hasTranslation || showOriginal) ? region.ocr_assist_candidate_table_data : null,
      assistStatus: (!hasTranslation || showOriginal) ? region.ocr_assist_status : null,
    })));
  const activeDownloads = showOriginal && result.original_downloads ? result.original_downloads : (result.downloads || []);
  const emptyPages = result.diagnostics?.empty_pages || [];
  const llmStats = result.diagnostics?.llm_correction;
  const llmSummary = result.llm_correction_enabled
    ? (llmStats?.error_blocks > 0
      ? ' · LLM offline (regex cleanup applied)'
      : llmStats
        ? ` · LLM OCR correction (${llmStats.modified_blocks || 0}/${llmStats.attempted_blocks || 0} refined)`
        : ' · LLM OCR correction enabled')
    : '';
  const extractionId = result.diagnostics?.extraction_id || result.extraction_id;
  const total = result.summary?.timings?.total_api_seconds;
  const metrics = [
    ['Pages', number.format(result.summary?.page_count ?? pages.length)],
    ['Regions', number.format(result.summary?.region_count ?? 0)],
    ['Tables', number.format(result.summary?.table_count ?? 0)],
    ['Runtime', typeof total === 'number' ? formatDuration(total) : '—'],
  ];

  async function handlePostTranslate() {
    if (!extractionId || !postTarget || translating) return;
    setTranslating(true);
    setTranslateError('');
    setCopyStatus('');
    try {
      const translated = await translateExtraction({
        extractionId,
        targetLanguage: postTarget,
        sourceLanguage: postSource || 'auto',
      });
      onTranslated?.(translated);
    } catch (exc) {
      setTranslateError(exc.message || 'Translation failed.');
    } finally {
      setTranslating(false);
    }
  }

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
    {(result.request_id || result.model || hasTranslation) && <Typography variant="caption" color="text.secondary" display="block" sx={{ mt: 1 }}>
      {result.request_id ? `Request ${result.request_id}` : ''}
      {result.model ? `${result.request_id ? ' · ' : ''}${result.model}` : ''}
      {llmSummary}
      {hasTranslation ? ` · Converted ${result.translation.source_language_name || result.translation.source_language} → ${result.translation.target_language_name || result.translation.target_language}` : ''}
    </Typography>}
    {emptyPages.length > 0 && <Alert severity="warning" sx={{ mt: 1.5 }}>
      No content was extracted from {emptyPages.length === 1 ? 'page' : 'pages'} {emptyPages.join(', ')}.
    </Alert>}
    <div className="metrics">{metrics.map(([label, value]) => <div key={label}><strong>{value}</strong><span>{label}</span></div>)}</div>
    {(hasTranslation || (extractionId && targetOptions.length > 0)) && <div className="translation-bar">
      {extractionId && targetOptions.length > 0 && <div className="translate-actions">
        <TextField select size="small" label="From" value={postSource}
          onChange={(event) => setPostSource(event.target.value)} disabled={translating} sx={{ minWidth: 125 }}>
          {sourceOptions.map((lang) => <MenuItem key={lang.code} value={lang.code}>{lang.name}</MenuItem>)}
        </TextField>
        <TextField select size="small" label="Convert to" value={postTarget}
          onChange={(event) => setPostTarget(event.target.value)} disabled={translating} sx={{ minWidth: 145 }}>
          {targetOptions.map((lang) => <MenuItem key={lang.code} value={lang.code}>{lang.name} ({lang.code})</MenuItem>)}
        </TextField>
        <Button size="small" variant="contained" disabled={translating || !postTarget}
          startIcon={translating ? <CircularProgress size={14} color="inherit" /> : <TranslateRounded />}
          onClick={handlePostTranslate}>
          {translating ? 'Converting…' : 'Convert'}
        </Button>
      </div>}
      {hasTranslation && <ToggleButtonGroup size="small" exclusive value={viewMode}
        onChange={(_, val) => { if (val) { setViewMode(val); setCopyStatus(''); } }}
        aria-label="Language view toggle">
        <ToggleButton value="translated">
          Translated ({result.translation.target_language_name || result.translation.target_language})
        </ToggleButton>
        <ToggleButton value="original">
          Original ({result.translation.source_language_name || result.translation.source_language})
        </ToggleButton>
      </ToggleButtonGroup>}
    </div>}
    {translateError && <Alert severity="error" sx={{ mt: 1 }}>{translateError}</Alert>}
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
        {tables.length ? tables.map(({
          page: pageNumber, rows, fallbackText, ocrOriginalRows, reviewCells, alternativeRows, assistStatus,
        }, index) => {
          const reviewByCell = new Map(reviewCells.map((cell) => [`${cell.row}:${cell.column}`, cell]));
          return <article className="text-page" key={`${pageNumber}-${index}`}>
          <h3>Page {pageNumber} · Table {index + 1}</h3>
          {assistStatus === 'applied' && <Typography variant="caption" color="text.secondary">
            IndicOCR table-crop pass applied. Highlighted cells differ from the original OCR; hover to compare.
          </Typography>}
          {assistStatus && assistStatus !== 'applied' && <Alert severity="warning" sx={{ mb: 1 }}>
            Handwriting assist did not replace this table ({assistStatus.replaceAll('_', ' ')}); the original grid was kept.
          </Alert>}
          <div className="table-scroll">{rows?.length
            ? <table aria-label={`Page ${pageNumber}, table ${index + 1}`}><tbody>
              {rows.map((row, rowIndex) => <tr key={rowIndex}>{row.map((cell, cellIndex) => {
                const review = reviewByCell.get(`${rowIndex}:${cellIndex}`);
                const props = {
                  key: cellIndex,
                  className: review ? 'ocr-cell-review' : undefined,
                  title: review ? `Original OCR: ${review.original}` : undefined,
                };
                return rowIndex === 0
                  ? <th {...props} scope="col">{cell}</th>
                  : <td {...props}>{cell}</td>;
              })}</tr>)}
            </tbody></table> : <p>{fallbackText || 'No table cells were returned.'}</p>}</div>
          {ocrOriginalRows?.length > 0 && <details className="ocr-table-review">
            <summary>Compare original OCR ({reviewCells.length} differing cells)</summary>
            <div className="table-scroll"><table aria-label={`Original OCR for page ${pageNumber}, table ${index + 1}`}><tbody>
              {ocrOriginalRows.map((row, rowIndex) => <tr key={rowIndex}>{row.map((cell, cellIndex) => (
                rowIndex === 0
                  ? <th key={cellIndex} scope="col">{cell}</th>
                  : <td key={cellIndex}>{cell}</td>
              ))}</tr>)}
            </tbody></table></div>
          </details>}
          {alternativeRows?.length > 0 && <details className="ocr-table-review">
            <summary>Review candidate table (structure did not match)</summary>
            <div className="table-scroll"><table aria-label={`Unaligned IndicOCR candidate for page ${pageNumber}, table ${index + 1}`}><tbody>
              {alternativeRows.map((row, rowIndex) => <tr key={rowIndex}>{row.map((cell, cellIndex) => (
                rowIndex === 0
                  ? <th key={cellIndex} scope="col">{cell}</th>
                  : <td key={cellIndex}>{cell}</td>
              ))}</tr>)}
            </tbody></table></div>
          </details>}
        </article>;
        }) : <div className="empty-pane">No tables detected on the selected pages.</div>}
      </div>}
      {tab === 'exports' && <ExportList downloads={activeDownloads
        .filter((item) => /\.(docx|pdf|xlsx)$/i.test(item.filename))} />}
    </div>
  </>;
}

export default function App({ themeMode = 'light', onToggleTheme } = {}) {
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
  const [ocrEngine, setOcrEngine] = useState('vl');
  const [llmCorrection, setLlmCorrection] = useState(false);
  const [languageCatalog, setLanguageCatalog] = useState({ ready: false, target_languages: [], source_languages: [] });
  const [targetLanguage, setTargetLanguage] = useState('');
  const [savedExtractions, setSavedExtractions] = useState([]);
  const [selectedSavedId, setSelectedSavedId] = useState('');
  const [loadingSaved, setLoadingSaved] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [previewing, setPreviewing] = useState(false);
  const [previewReady, setPreviewReady] = useState(false);
  const [previewPages, setPreviewPages] = useState([]);
  const [previewProgress, setPreviewProgress] = useState('');
  const [stopping, setStopping] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [previewUrl, setPreviewUrl] = useState(null);
  const [previewZoom, setPreviewZoom] = useState(1);
  const input = useRef(null);
  const inspection = useRef(null);
  const result = results[resultIndex];
  const indicAvailable = Array.isArray(languageCatalog.ocr_engines)
    && languageCatalog.ocr_engines.some((engine) => engine.id === 'indic' && engine.available !== false);
  const pageTotal = selection.reduce((sum, item) => sum + (item.pages || 0), 0);
  const hasUnknownCounts = selection.some((item) => !item.pages);
  const passwordField = useRef(null);
  const dragDepth = useRef(0);
  const submitLock = useRef(false);
  const previewLock = useRef(false);
  const stopController = useRef(null);
  const reconnectedToken = useRef(null);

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
    readLanguages(controller.signal)
      .then((langs) => { if (active && langs) setLanguageCatalog(langs); })
      .catch(() => {});
    listExtractions(controller.signal)
      .then((data) => {
        if (!active || !data?.extractions) return;
        setSavedExtractions(data.extractions);
        setSelectedSavedId((prev) => (
          prev && data.extractions.some((item) => item.extraction_id === prev) ? prev : ''
        ));
      })
      .catch(() => {});
    return () => { active = false; window.clearTimeout(timeout); controller.abort(); };
  }, [refresh]);

  async function handleLoadSavedExtraction() {
    if (!selectedSavedId || loadingSaved || busy) return;
    setLoadingSaved(true);
    setError('');
    try {
      const loaded = await loadExtraction(selectedSavedId);
      setResults([{ ...loaded, selectionPath: loaded.filename }]);
      setResultIndex(0);
    } catch (exc) {
      setError(exc.message || 'Could not load saved extraction.');
    } finally {
      setLoadingSaved(false);
    }
  }

  useEffect(() => () => {
    if (previewUrl?.url?.startsWith('blob:')) URL.revokeObjectURL(previewUrl.url);
  }, [previewUrl]);

  useEffect(() => () => inspection.current?.abort(), []);

  useEffect(() => {
    let active = true;
    let pollTimer;
    let elapsedTimer;
    const controller = new AbortController();

    const formatPhaseDetail = (ev) => {
      const total = ev.total_pages || 0;
      const current = Math.max(0, Math.min(ev.completed_pages || 0, total));
      const base = {
        opening: 'Opening PDF',
        waiting: 'Queued for OCR',
        reading: 'Reading PDF pages',
        starting: 'Starting OCR engine',
        extracting: `${current}/${total} pages processed`,
        grid_ocr: ev.detail || `Reading bordered tables (${current}/${total})`,
        table_assist: ev.detail || `Refining handwritten tables (${current}/${total})`,
        layout: 'Organizing extracted content',
        translating: `Translating (${current}/${total} pages)`,
        exporting: 'Building Word and PDF',
        finalizing: 'Final checks',
      }[ev.phase] || ev.detail || 'Processing PDF';
      return ev.filename ? `${ev.filename} · ${base}` : base;
    };

    const applyActiveEvent = (ev) => {
      const pct = Math.min(99, Math.max(0, Math.floor(100 * (ev.fraction ?? 0))));
      const total = ev.total_pages || null;
      const current = ev.completed_pages || 0;
      setProgress({
        value: pct,
        detail: formatPhaseDetail(ev),
        extracted: current,
        total,
        indeterminate: Boolean(ev.indeterminate),
        phaseLabel: ev.phase === 'waiting' ? 'Queued' : 'Starting',
      });
      if (typeof ev.elapsed_seconds === 'number') setElapsed(ev.elapsed_seconds);
      if (ev.stop_requested) setStopping(true);
    };

    const pollReconnected = async (token) => {
      if (!active || submitLock.current || reconnectedToken.current !== token) return;
      const data = await readProgress(token, controller.signal).catch(() => null);
      if (!active || reconnectedToken.current !== token) return;
      if (!data || !data.active) {
        const finalPhase = data?.phase || 'completed';
        const stopped = finalPhase === 'stopped' || Boolean(data?.stop_requested);
        const failed = finalPhase === 'failed';
        reconnectedToken.current = null;
        window.clearInterval(elapsedTimer);
        setStopping(false);
        setBusy(false);
        setProgress({
          value: stopped || failed ? Math.min(99, Math.floor(100 * (data?.fraction ?? 0))) : 100,
          stopped,
          attention: failed,
          detail: stopped ? 'Extraction stopped from backend'
            : failed ? (data?.detail || 'Extraction failed')
            : `${data?.filename || 'Document'} · Extraction complete (open from previous extractions)`,
          extracted: data?.completed_pages || 0,
          total: data?.total_pages || null,
        });
        setRefresh((v) => v + 1);
        return;
      }
      applyActiveEvent(data);
      pollTimer = window.setTimeout(() => pollReconnected(token), 400);
    };

    readActiveProgress(controller.signal)
      .then((data) => {
        if (!active || !data?.active || !data?.token || submitLock.current) return;
        reconnectedToken.current = data.token;
        setBusy(true);
        if (data.ocr_engine === 'indic' || data.ocr_engine === 'vl') setOcrEngine(data.ocr_engine);
        applyActiveEvent(data);
        elapsedTimer = window.setInterval(() => setElapsed((prev) => prev + 1), 1000);
        pollTimer = window.setTimeout(() => pollReconnected(data.token), 400);
      })
      .catch(() => {});

    return () => {
      active = false;
      window.clearTimeout(pollTimer);
      window.clearInterval(elapsedTimer);
      controller.abort();
    };
  }, []);

  async function selectFiles(entries) {
    if (submitLock.current || previewLock.current) return;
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
    setSelectedSavedId('');
    setProgress(null);
    setPreviewReady(false);
    setPreviewPages([]);
    setPreviewProgress('');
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
    if (submitLock.current || previewLock.current) return;
    const files = droppedFiles(event.dataTransfer);
    if (files.length) selectFiles(files);
    else setError('Choose PDF or image files using Browse files.');
  }

  async function handleCreatePreprocessingPreview() {
    if (!selection.length || submitLock.current || previewLock.current) return;
    previewLock.current = true;
    setPreviewing(true);
    setPreviewReady(false);
    setPreviewPages([]);
    setError('');
    setNotice('');
    const completedPreviews = [];
    try {
      for (const [index, item] of selection.entries()) {
        setPreviewProgress(`Preparing ${item.path} (${index + 1}/${selection.length})`);
        const data = await preprocessPreview(item.file, password, undefined, {
          enableStampRemoval: true,
        });
        completedPreviews.push(...data.pages.map((page) => ({
          ...page,
          filename: data.filename || item.path,
          fileId: item.id,
        })));
        setPreviewPages([...completedPreviews]);
      }
      if (!completedPreviews.length) {
        throw new Error('The preprocessing step did not return any page previews.');
      }
      setPreviewReady(true);
      setPreviewProgress(`Preview ready · ${completedPreviews.length} page${completedPreviews.length === 1 ? '' : 's'}`);
    } catch (exception) {
      setError(exception.message || 'Could not create preprocessing preview.');
      setPreviewProgress('');
    } finally {
      previewLock.current = false;
      setPreviewing(false);
    }
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (!selection.length || !previewReady || submitLock.current || previewLock.current) return;
    submitLock.current = true;
    const stop = new AbortController();
    stopController.current = stop;
    const sound = prepareCompletionSound();
    setBusy(true);
    setError('');
    setNotice('');
    setResults([]);
    setResultIndex(0);
    setSelectedSavedId('');
    setElapsed(0);
    const started = performance.now();
    const timer = window.setInterval(() => setElapsed((performance.now() - started) / 1000), 250);
    const useLlmCorrection = Boolean(llmCorrection);
    const selectedOcrEngine = ocrEngine || 'vl';
    const useHandwritingTableAssist = selectedOcrEngine === 'vl' && indicAvailable;
    const selectedTargetLang = targetLanguage || '';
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
            const baseDetail = {
              opening: 'Opening PDF', waiting: 'Queued for OCR', reading: 'Reading PDF pages',
              starting: 'Starting OCR engine',
              extracting: `${current}/${total} pages processed`,
              grid_ocr: event.detail || `Reading bordered tables (${current}/${total})`,
              table_assist: event.detail || `Refining handwritten tables (${current}/${total})`,
              layout: 'Organizing extracted content',
              translating: `Translating to ${selectedTargetLang.toUpperCase()} (${current}/${total} pages)`,
              exporting: 'Building Word and PDF', finalizing: 'Final checks',
            }[event.phase] || event.detail || 'Processing PDF';
            const indeterminate = Boolean(event.indeterminate);
            const phaseLabel = event.phase === 'waiting' ? 'Queued' : 'Starting';
            const engineNote = selectedOcrEngine === 'indic'
              ? ' · IndicOCR Q8_0'
              : useHandwritingTableAssist ? ' · handwriting table assist' : '';
            const llmNote = useLlmCorrection ? ' · LLM correction' : '';
            const detail = event.phase === 'extracting'
              ? `${baseDetail}${engineNote}${llmNote}` : baseDetail;
            const extractedDisplay = (event.phase === 'grid_ocr' || event.phase === 'table_assist')
              ? (item.pages || 0) : current;
            shownPercent = Math.max(shownPercent,
              Math.min(99, Math.floor(100 * (completedWork + fraction * fileWork) / totalWork)));
            setProgress({
              value: shownPercent, detail: `${prefix} · ${detail}`,
              extracted: extractedPages + extractedDisplay, total: runPageTotal,
              indeterminate, phaseLabel,
            });
          }, stop.signal, {
            enableLlmCorrection: useLlmCorrection,
            enableHandwritingTableAssist: useHandwritingTableAssist,
            enableStampRemoval: true,
            ocrEngine: selectedOcrEngine,
            targetLanguage: selectedTargetLang,
          });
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

  async function stopExtraction() {
    if (stopController.current && !stopController.current.signal.aborted) {
      setStopping(true);
      stopController.current.abort();
      return;
    }
    if (reconnectedToken.current) {
      const token = reconnectedToken.current;
      setStopping(true);
      try {
        await stopProgress(token, { force: true });
      } catch {
        // Keep polling until backend confirms stop.
      }
    }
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
            {onToggleTheme && <Tooltip title={themeMode === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}>
              <IconButton
                size="small"
                className="theme-toggle"
                aria-label={themeMode === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
                aria-pressed={themeMode === 'dark'}
                onClick={onToggleTheme}
              >
                {themeMode === 'dark' ? <LightModeRounded fontSize="small" /> : <DarkModeRounded fontSize="small" />}
              </IconButton>
            </Tooltip>}
          </div>
          <h1 id="workspace-title">Extract text and tables from PDFs &amp; images</h1>
          <p>Upload a digital PDF, scanned PDF or document image, review the results by page and download the files you need.</p>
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
              <input hidden ref={input} type="file" disabled={busy || previewing}
                accept=".pdf,.png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff,application/pdf,image/*" multiple
                onChange={(event) => { selectFiles(pickedFiles(event.target.files)); event.target.value = ''; }} />
              <div className={`dropzone ${dragging ? 'dragging' : ''}`}
                onDragEnter={(event) => { event.preventDefault(); dragDepth.current += 1; if (!busy && !previewing) setDragging(true); }}
                onDragLeave={(event) => { event.preventDefault(); dragDepth.current -= 1; if (dragDepth.current <= 0) setDragging(false); }}
                onDragOver={(event) => event.preventDefault()} onDrop={handleDrop}>
                <div className="file-symbol"><PictureAsPdfOutlined /></div>
                <strong>Drop PDF or image files here</strong>
                <div className="picker-buttons">
                  <Button type="button" variant="outlined" disabled={busy || previewing} onClick={() => input.current?.click()}>Browse files</Button>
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
                  <Button type="button" size="small" disabled={busy || previewing} onClick={() => selectFiles([])}>Clear selection</Button>
                </div>
                {!selection.length && <Alert severity="info" className="selection-note">
                  Choose a non-empty PDF or image file to continue.
                </Alert>}
              </div>}
              {previewPages.length > 0 && <section className="preprocess-preview" aria-label="Preprocessing preview">
                <div className="preview-heading">
                  <div><strong>Preprocessing preview</strong><span>{previewProgress || 'Review these processed page images before OCR.'}</span></div>
                  <Chip size="small" color={previewReady ? 'success' : 'default'}
                    label={previewReady ? 'Ready for review' : 'Previewing'} />
                </div>
                {!previewReady && <Alert severity="info" sx={{ mb: 1 }}>
                  OCR has not started. Preview images are still being prepared.
                </Alert>}
                <div className="preprocess-preview-grid">
                  {previewPages.map((page) => <figure className="preprocess-page" key={`${page.fileId}-${page.page_number}`}>
                    <ButtonBase className="preprocess-page-open"
                      aria-label={`Enlarge preprocessed page ${page.page_number} of ${page.filename}`}
                      onClick={() => {
                        setPreviewZoom(1);
                        setPreviewUrl({
                          url: page.image,
                          name: `${page.filename} · Preprocessed page ${page.page_number}`,
                          downloadName: `${page.filename.replace(/\.[^.]+$/, '')}_preprocessed_page_${page.page_number}.jpg`,
                          isImage: true,
                          isPreprocessed: true,
                        });
                      }}>
                      <img src={page.image} alt="" />
                    </ButtonBase>
                    <figcaption>{page.filename} · Page {page.page_number} · {number.format(page.width)} × {number.format(page.height)} px</figcaption>
                    <span className="preview-zoom-hint">Click image to enlarge</span>
                  </figure>)}
                </div>
                {previewReady && <Alert severity="success" sx={{ mt: 1 }}>
                  Review the pages above. OCR will begin only after you select “Continue to OCR”.
                </Alert>}
              </section>}
              <TextField className="password-field" fullWidth size="small" label="PDF password (optional)" type={reveal ? 'text' : 'password'}
                value={password} onChange={(event) => {
                  setPassword(event.target.value);
                  setPreviewReady(false);
                  setPreviewPages([]);
                  setPreviewProgress('');
                }} autoComplete="off"
                inputRef={passwordField} disabled={busy || previewing}
                slotProps={{ input: {
                  startAdornment: <InputAdornment position="start"><LockOutlined fontSize="small" /></InputAdornment>,
                  endAdornment: <InputAdornment position="end"><IconButton size="small" edge="end" disabled={busy || previewing}
                    aria-label={reveal ? 'Hide password' : 'Show password'} onClick={() => setReveal((value) => !value)}>
                    {reveal ? <VisibilityOffOutlined fontSize="small" /> : <VisibilityOutlined fontSize="small" />}
                  </IconButton></InputAdornment>,
                } }} />
              <div className="ocr-engine-option">
                <TextField
                  select
                  fullWidth
                  size="small"
                  label="OCR Engine"
                  value={ocrEngine}
                  onChange={(event) => setOcrEngine(event.target.value)}
                  disabled={busy || previewing}
                  slotProps={{
                    input: {
                      startAdornment: <InputAdornment position="start"><AutoAwesomeRounded fontSize="small" /></InputAdornment>,
                    },
                  }}
                >
                  <MenuItem value="vl">PaddleOCR-VL 1.5 (Default — Portuguese &amp; all scripts)</MenuItem>
                  <MenuItem
                    value="indic"
                    disabled={Array.isArray(languageCatalog.ocr_engines)
                      && languageCatalog.ocr_engines.some((eng) => eng.id === 'indic' && eng.available === false)}
                  >
                    IndicOCR Q8_0 (Best — Marathi, Hindi &amp; English, offline)
                  </MenuItem>
                </TextField>
                <Typography variant="caption" color="text.secondary" className="llm-option-note">
                  {ocrEngine === 'indic'
                    ? 'Offline AI4Bharat VLM via llama.cpp — highest accuracy for handwritten/typed Marathi & English + HTML tables'
                    : 'Default: layout-aware VLM for Portuguese, multi-column docs, tables & mixed scripts (adaptive preprocessing)'}
                </Typography>
              </div>
              <div className="llm-option">
                <div className="llm-option-header">
                  <Tooltip title="Fixes Latin OCR typos using local LLM (slower on CPU; auto-skips non-Latin scripts)" arrow placement="top-start">
                    <FormControlLabel
                      className="llm-option-toggle"
                      control={<Switch size="small" checked={llmCorrection} disabled={busy || previewing}
                        onChange={(event) => setLlmCorrection(event.target.checked)}
                        inputProps={{ 'aria-label': 'LLM OCR Correction' }} />}
                      label="LLM OCR Correction"
                    />
                  </Tooltip>
                  <span className={`llm-state-pill ${llmCorrection ? 'on' : 'off'}`} aria-hidden="true">
                    {llmCorrection ? 'ON' : 'OFF'}
                  </span>
                </div>
                <Typography variant="caption" color="text.secondary" className="llm-option-note">
                  {llmCorrection
                    ? 'Active: refines Latin OCR text per page (slower; auto-skips non-Latin scripts)'
                    : 'Off (faster): deterministic OCR cleanup only'}
                </Typography>
              </div>
              <div className="translate-option">
                <TextField
                  select
                  fullWidth
                  size="small"
                  label="Auto-convert on extract (optional)"
                  value={targetLanguage}
                  onChange={(event) => setTargetLanguage(event.target.value)}
                  disabled={busy || previewing}
                  slotProps={{
                    input: {
                      startAdornment: <InputAdornment position="start"><TranslateRounded fontSize="small" /></InputAdornment>,
                    },
                  }}
                >
                  <MenuItem value="">Original (No conversion)</MenuItem>
                  {(languageCatalog.target_languages || []).map((lang) => (
                    <MenuItem key={lang.code} value={lang.code}>{lang.name} ({lang.code})</MenuItem>
                  ))}
                </TextField>
                <Typography variant="caption" color="text.secondary" className="llm-option-note">
                  {(languageCatalog.target_languages || []).length > 0
                    ? 'Select a language to convert during Extract File, or convert any result on the right'
                    : 'Run backend setup_translation_models.py to install offline language packs'}
                </Typography>
              </div>
              {notice && <Alert severity="warning" className="upload-notice" sx={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' }}>{notice}</Alert>}
              {error && <Alert severity="error" className="upload-notice">{error}</Alert>}
            </div>
            <div className="upload-controls">
              {progress && <div className={`progress-card ${progress.stopped ? 'progress-stopped' : ''}`} aria-live="polite">
                <div><strong>{progress.indeterminate ? progress.phaseLabel : `${progress.value}%`}</strong><span>{formatDuration(elapsed)} elapsed</span></div>
                <LinearProgress
                  variant={progress.indeterminate ? 'indeterminate' : 'determinate'}
                  color={progress.attention || progress.stopped || stopping ? 'warning' : 'primary'}
                  value={progress.value}
                  aria-label={progress.indeterminate ? progress.phaseLabel : 'Extraction progress'}
                  aria-valuetext={progress.attention ? `Needs attention at ${progress.value}%` : undefined}
                />
                <div className="progress-detail"><span>{stopping ? 'Stopping after the current step…' : progress.detail}</span><span>{progress.extracted}{progress.total === null ? '' : ` / ${progress.total}`} pages</span></div>
              </div>}
              <div className="upload-action">
                <Button type={previewReady ? 'submit' : 'button'} variant="contained" fullWidth
                  disabled={busy || previewing || !selection.length}
                  onClick={previewReady ? undefined : handleCreatePreprocessingPreview}
                  startIcon={busy || previewing ? <CircularProgress size={16} color="inherit" /> : previewReady ? <AutoAwesomeRounded /> : <ImageOutlined />}
                  endIcon={busy ? undefined : <ArrowForwardRounded />} className="extract-button">
                  {busy ? stopping ? 'Stopping…' : 'Extracting…'
                    : previewing ? 'Preparing preview…'
                    : previewReady ? 'Continue to OCR'
                    : 'Preview preprocessing'}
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
            <div><h2 id="results-title">Extraction results</h2><p>Review content, convert languages, and download exports.</p></div>
          </div>
          {!busy && savedExtractions.length > 0 && <div className="saved-loader">
            <TextField select size="small" label="Open previous extraction" value={selectedSavedId}
              onChange={(event) => setSelectedSavedId(event.target.value)} disabled={loadingSaved} sx={{ flex: 1, minWidth: 180 }}>
              {selectedSavedId && <MenuItem value=""><em>Clear selection</em></MenuItem>}
              {savedExtractions.map((item) => (
                <MenuItem key={item.extraction_id} value={item.extraction_id}>
                  {item.extraction_id} · {item.filename} ({item.page_count}p){item.ocr_engine === 'indic' ? ' · IndicOCR' : ''}
                </MenuItem>
              ))}
            </TextField>
            <Button size="small" variant="outlined" disabled={loadingSaved || !selectedSavedId}
              onClick={handleLoadSavedExtraction}>
              {loadingSaved ? 'Loading…' : 'Open'}
            </Button>
          </div>}
          {results.length > 1 && <TextField select fullWidth size="small" label="Processed file" value={resultIndex}
            onChange={(event) => setResultIndex(Number(event.target.value))} sx={{ mb: 1.5 }}>
            {results.map((item, index) => <MenuItem key={index} value={index}>{item.selectionPath}</MenuItem>)}
          </TextField>}
          {result && <div className="result-content" tabIndex={0} aria-label="Document results">
            <Results
              key={`${resultIndex}-${result.diagnostics?.extraction_id || ''}`}
              result={result}
              languageCatalog={languageCatalog}
              onTranslated={(translatedResponse) => {
                setResults((current) => current.map((entry, idx) => (
                  idx === resultIndex
                    ? {
                        ...entry,
                        ...translatedResponse,
                        selectionPath: entry.selectionPath,
                        original_downloads: entry.original_downloads || entry.downloads,
                      }
                    : entry
                )));
              }}
            />
          </div>}
          {!result && <div className="result-empty">
            <div className="empty-symbol"><DescriptionOutlined /></div>
            <strong>{busy ? 'Processing your document' : progress?.stopped ? 'Extraction stopped' : progress?.attention ? 'Extraction needs attention' : 'Your results will appear here'}</strong>
            <p>{busy ? (ocrEngine === 'indic'
              ? (llmCorrection ? 'Running offline IndicOCR Q8_0 with LLM correction.' : 'Running offline IndicOCR Q8_0 (AI4Bharat / Bodhan AI) via llama.cpp.')
              : (llmCorrection ? 'Extraction can take longer for scanned pages or images (LLM OCR correction enabled).' : 'Extraction can take longer for scanned pages or images.'))
              : progress?.stopped ? 'Select Preview preprocessing or Continue to OCR to try again.' : progress?.attention ? 'Check the message in the upload panel, then try again.' : 'Extract a PDF or image to see its text, tables, and available downloads.'}</p>
            {!busy && <div className="format-list">
              <Chip size="small" icon={<TextSnippetOutlined />} label="Text" />
              <Chip size="small" icon={<TableChartOutlined />} label="Tables" />
              <Chip size="small" icon={<ArrowDownwardRounded />} label="Exports" />
            </div>}
          </div>}
        </Paper>
      </div>
    </main>

    <Dialog open={Boolean(previewUrl)} onClose={() => { setPreviewUrl(null); setPreviewZoom(1); }}
      fullScreen={Boolean(previewUrl?.isPreprocessed)} fullWidth maxWidth="md">
      <DialogTitle className="preview-title">
        <span>{previewUrl?.name || 'File preview'}</span>
        <div className="preview-title-actions">
          {previewUrl?.isPreprocessed && <>
            <Button component="a" href={previewUrl.url}
              download={previewUrl.downloadName || 'preprocessed-page.jpg'}
              size="small" startIcon={<DownloadRounded />}>
              Download
            </Button>
            <IconButton aria-label="Zoom out" title="Zoom out" disabled={previewZoom <= 0.5}
              onClick={() => setPreviewZoom((zoom) => Math.max(0.5, Number((zoom - 0.25).toFixed(2))))}>
              <ZoomOutRounded />
            </IconButton>
            <span className="preview-zoom-level" aria-live="polite">{Math.round(previewZoom * 100)}%</span>
            <IconButton aria-label="Zoom in" title="Zoom in" disabled={previewZoom >= 4}
              onClick={() => setPreviewZoom((zoom) => Math.min(4, Number((zoom + 0.25).toFixed(2))))}>
              <ZoomInRounded />
            </IconButton>
            <IconButton aria-label="Reset zoom" title="Fit to screen" disabled={previewZoom === 1}
              onClick={() => setPreviewZoom(1)}>
              <FitScreenRounded />
            </IconButton>
          </>}
          <IconButton aria-label="Close preview" onClick={() => { setPreviewUrl(null); setPreviewZoom(1); }}>
            <CloseRounded />
          </IconButton>
        </div>
      </DialogTitle>
      <DialogContent dividers sx={previewUrl?.isPreprocessed
        ? { p: 0, overflow: 'auto' }
        : { p: 0 }}>
        {previewUrl && (previewUrl.isImage
          ? previewUrl.isPreprocessed
            ? <Box sx={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              minWidth: `${95 * previewZoom}vw`,
              minHeight: `${88 * previewZoom}vh`,
              p: 1,
              boxSizing: 'border-box',
            }}>
              <Box component="img" src={previewUrl.url} alt={previewUrl.name || 'Preprocessed page'}
                sx={{
                  width: `${95 * previewZoom}vw`,
                  height: `${86 * previewZoom}vh`,
                  maxWidth: 'none',
                  maxHeight: 'none',
                  objectFit: 'contain',
                  display: 'block',
                  backgroundColor: '#fff',
                }} />
            </Box>
            : <Box component="img" src={previewUrl.url} alt={previewUrl.name || 'Image preview'}
              sx={{ maxWidth: '100%', maxHeight: '70vh', display: 'block', margin: '0 auto', p: 2 }} />
          : <Box component="iframe" src={previewUrl.url} title="PDF preview"
            sx={{ width: '100%', height: '70vh', border: 0, display: 'block' }} />)}
      </DialogContent>
    </Dialog>
  </div>;
}
