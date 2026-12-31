import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Alert, Box, Button, ButtonBase, Chip, CircularProgress, Collapse, Dialog, DialogContent,
  DialogTitle, Drawer, FormControlLabel, IconButton, InputAdornment, LinearProgress, MenuItem,
  Paper, Snackbar, Switch, Tab, Tabs, TextField, ToggleButton, ToggleButtonGroup, Tooltip,
  Typography,
} from '@mui/material';
import AddRounded from '@mui/icons-material/AddRounded';
import ArchiveOutlined from '@mui/icons-material/ArchiveOutlined';
import ArrowDownwardRounded from '@mui/icons-material/ArrowDownwardRounded';
import ArrowForwardRounded from '@mui/icons-material/ArrowForwardRounded';
import AutoAwesomeRounded from '@mui/icons-material/AutoAwesomeRounded';
import ChevronLeftRounded from '@mui/icons-material/ChevronLeftRounded';
import ChevronRightRounded from '@mui/icons-material/ChevronRightRounded';
import CloseRounded from '@mui/icons-material/CloseRounded';
import CloudUploadOutlined from '@mui/icons-material/CloudUploadOutlined';
import CompareRounded from '@mui/icons-material/CompareRounded';
import ContentCopyRounded from '@mui/icons-material/ContentCopyRounded';
import DarkModeRounded from '@mui/icons-material/DarkModeRounded';
import DataObjectOutlined from '@mui/icons-material/DataObjectOutlined';
import DeleteOutlineRounded from '@mui/icons-material/DeleteOutlineRounded';
import DescriptionOutlined from '@mui/icons-material/DescriptionOutlined';
import DownloadRounded from '@mui/icons-material/DownloadRounded';
import EditOutlined from '@mui/icons-material/EditOutlined';
import ExpandLessRounded from '@mui/icons-material/ExpandLessRounded';
import ExpandMoreRounded from '@mui/icons-material/ExpandMoreRounded';
import FitScreenRounded from '@mui/icons-material/FitScreenRounded';
import FormatAlignJustifyRounded from '@mui/icons-material/FormatAlignJustifyRounded';
import HistoryRounded from '@mui/icons-material/HistoryRounded';
import ImageOutlined from '@mui/icons-material/ImageOutlined';
import InsertDriveFileOutlined from '@mui/icons-material/InsertDriveFileOutlined';
import LightModeRounded from '@mui/icons-material/LightModeRounded';
import LockOutlined from '@mui/icons-material/LockOutlined';
import PictureAsPdfOutlined from '@mui/icons-material/PictureAsPdfOutlined';
import RefreshRounded from '@mui/icons-material/RefreshRounded';
import SearchRounded from '@mui/icons-material/SearchRounded';
import StopRounded from '@mui/icons-material/StopRounded';
import TableChartOutlined from '@mui/icons-material/TableChartOutlined';
import TextSnippetOutlined from '@mui/icons-material/TextSnippetOutlined';
import TranslateRounded from '@mui/icons-material/TranslateRounded';
import TuneRounded from '@mui/icons-material/TuneRounded';
import VisibilityOffOutlined from '@mui/icons-material/VisibilityOffOutlined';
import VisibilityOutlined from '@mui/icons-material/VisibilityOutlined';
import WarningAmberRounded from '@mui/icons-material/WarningAmberRounded';
import ZoomInRounded from '@mui/icons-material/ZoomInRounded';
import ZoomOutRounded from '@mui/icons-material/ZoomOutRounded';
import onskLogo from './assets/onsk-logo.png';
import {
  apiUrl, deleteExtraction, extractPdf, inspectPdf, listExtractions, loadExtraction, preprocessPreview,
  readActiveProgress, readHealth, readLanguages, readProgress, savePageText, stopProgress, translateExtraction,
  updateExtractionFormat,
} from './api';
import { finishCompletionSound, prepareCompletionSound } from './completionSound';
import { droppedFiles, pickedFiles } from './selection';

const number = new Intl.NumberFormat();
const SUPPORTED_INPUT_RE = /\.(pdf|png|jpe?g|webp|bmp|tiff?)$/i;
const IMAGE_INPUT_RE = /\.(png|jpe?g|webp|bmp|tiff?)$/i;

const exportIcons = {
  Word: DescriptionOutlined,
  PDF: PictureAsPdfOutlined,
  Excel: TableChartOutlined,
  Text: TextSnippetOutlined,
  JSON: DataObjectOutlined,
  'HTML gallery': ArchiveOutlined,
};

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

function formatBytes(size) {
  if (!Number.isFinite(size) || size <= 0) return '';
  return size >= 1048576
    ? `${(size / 1048576).toFixed(1)} MB`
    : `${Math.max(1, Math.round(size / 1024))} KB`;
}

function formatTimestamp(iso) {
  if (!iso) return '';
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return '';
  return dt.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

function humanizeReason(reason) {
  const raw = String(reason || '').trim();
  const map = {
    collapsed_repetition_loop: 'Collapsed repetition loop',
    latex_math_hallucination: 'LaTeX hallucination cleared',
    latex_fraction_loop: 'LaTeX fraction loop cleared',
    stripped_meta_placeholder: 'Meta placeholder removed',
    stripped_nested_table_html: 'Nested table HTML unwrapped',
    empty_after_cleanup: 'Cleared after cleanup',
  };
  return map[raw] || raw.replaceAll('_', ' ') || 'Flagged for review';
}

function stripInlineCount(text) {
  return String(text || '').replace(/\s*\(\d+\s*\/\s*\d+(?:\s*pages?)?\)/gi, '').trim();
}

function FileSize({ size }) {
  return formatBytes(size) || '—';
}

function ExportList({ downloads, onToast }) {
  const [sizes, setSizes] = useState({});

  useEffect(() => {
    let active = true;
    const controller = new AbortController();
    downloads.forEach(({ path }) => {
      if (sizes[path] !== undefined) return;
      fetch(apiUrl(path), { method: 'HEAD', signal: controller.signal, cache: 'no-store' })
        .then((res) => {
          if (!res.ok) return;
          const len = Number(res.headers.get('content-length'));
          if (active && Number.isFinite(len) && len > 0) {
            setSizes((prev) => ({ ...prev, [path]: len }));
          }
        })
        .catch(() => {});
    });
    return () => { active = false; controller.abort(); };
  }, [downloads]);

  function handleDownloadAll() {
    if (!downloads.length) return;
    downloads.forEach((item, idx) => {
      window.setTimeout(() => {
        const link = document.createElement('a');
        link.href = apiUrl(item.path);
        link.download = item.filename || '';
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
      }, idx * 260);
    });
    onToast?.(`Downloading ${downloads.length} file${downloads.length === 1 ? '' : 's'}…`, 'info');
  }

  if (!downloads.length) {
    return <div className="empty-pane">No downloadable files were returned.</div>;
  }

  return <>
    <div className="exports-header">
      <span>{downloads.length} export file{downloads.length === 1 ? '' : 's'} ready</span>
      {downloads.length > 1 && <Button size="small" variant="contained" startIcon={<DownloadRounded />}
        onClick={handleDownloadAll}>
        Download all
      </Button>}
    </div>
    <div className="export-grid">
      {downloads.map(({ kind, filename, path }) => {
        const Icon = exportIcons[kind] || InsertDriveFileOutlined;
        const sizeText = sizes[path] ? formatBytes(sizes[path]) : '';
        const ext = (filename.split('.').pop() || '').toUpperCase();
        return <div className="export-card" key={path}>
          <div className="export-card-top">
            <span className="small-icon"><Icon fontSize="small" /></span>
            <div className="row-label">
              <strong>{kind}</strong>
              <span title={filename}>{filename}</span>
            </div>
          </div>
          <div className="export-card-foot">
            <span className="export-size-badge">
              {ext}{sizeText ? ` · ${sizeText}` : ''}
            </span>
            <Button component="a" href={apiUrl(path)} download={filename}
              aria-label={`Download ${filename}`} size="small" variant="outlined"
              startIcon={<DownloadRounded />}>
              Download
            </Button>
          </div>
        </div>;
      })}
    </div>
  </>;
}

function TableCard({ table, index, onOpenCompare }) {
  const {
    page: pageNumber, rows, fallbackText, ocrOriginalRows, reviewCells,
    gridReviewCells, alternativeRows, assistStatus,
  } = table;
  const hasOriginal = Boolean(ocrOriginalRows?.length > 0);
  const hasCandidate = Boolean(alternativeRows?.length > 0);
  const [view, setView] = useState('final');

  const reviewByCell = useMemo(
    () => new Map((reviewCells || []).map((cell) => [`${cell.row}:${cell.column}`, cell])),
    [reviewCells],
  );
  const gridReviewByCell = useMemo(
    () => new Map((gridReviewCells || []).map((cell) => [`${cell.row}:${cell.column}`, cell])),
    [gridReviewCells],
  );

  const renderGrid = (gridRows, mode) => (
    <div className="table-scroll">
      <table aria-label={`Page ${pageNumber}, table ${index + 1} (${mode})`}>
        <tbody>
          {gridRows.map((row, rowIndex) => (
            <tr key={rowIndex}>
              {row.map((cell, cellIndex) => {
                const key = `${rowIndex}:${cellIndex}`;
                const review = reviewByCell.get(key);
                const sanitized = gridReviewByCell.get(key);
                const Tag = rowIndex === 0 ? 'th' : 'td';
                const scopeProp = rowIndex === 0 ? { scope: 'col' } : {};

                if (mode === 'diff' && review) {
                  return (
                    <Tag key={cellIndex} {...scopeProp} className="ocr-cell-review">
                      <div className="cell-diff-stack">
                        <span className="diff-old">{review.original || '∅'}</span>
                        <span className="diff-new">{cell || '∅'}</span>
                      </div>
                    </Tag>
                  );
                }

                const isFinal = mode === 'final';
                const cls = isFinal
                  ? review ? 'ocr-cell-review' : sanitized ? 'ocr-cell-sanitized' : undefined
                  : undefined;
                const titleParts = [];
                if (isFinal && review) titleParts.push(`Original OCR: ${review.original}`);
                if (isFinal && sanitized) titleParts.push(`Review: ${humanizeReason(sanitized.reason)}`);
                return (
                  <Tag key={cellIndex} {...scopeProp} className={cls}
                    title={titleParts.length ? titleParts.join(' | ') : undefined}>
                    {cell}
                  </Tag>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );

  return <article className="text-page">
    <div className="page-card-head">
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
        <ButtonBase className="page-link-btn" onClick={() => onOpenCompare?.(pageNumber)}
          title={`Compare page ${pageNumber} side-by-side`}>
          Page {pageNumber}
        </ButtonBase>
        <h3>Table {index + 1}</h3>
        {reviewCells.length > 0 && <Chip size="small" variant="outlined" color="warning"
          sx={{ height: 22, fontSize: 10.5 }}
          label={`${reviewCells.length} updated cell${reviewCells.length === 1 ? '' : 's'}`} />}
        {gridReviewCells.length > 0 && <Chip size="small" variant="outlined" color="primary"
          sx={{ height: 22, fontSize: 10.5 }}
          label={`${gridReviewCells.length} sanitized`} />}
      </div>
      {(hasOriginal || hasCandidate) && <ToggleButtonGroup className="table-mode-toggle" size="small" exclusive
        value={view} onChange={(_, val) => { if (val) setView(val); }}
        aria-label={`Table ${index + 1} comparison mode`}>
        <ToggleButton value="final">Final</ToggleButton>
        {hasOriginal && <ToggleButton value="original">Original</ToggleButton>}
        {hasOriginal && <ToggleButton value="diff">Diff</ToggleButton>}
        {hasCandidate && <ToggleButton value="candidate">Candidate</ToggleButton>}
      </ToggleButtonGroup>}
    </div>

    {assistStatus === 'applied' && (reviewCells.length > 0 || gridReviewCells.length > 0) && (
      <div className="table-legend">
        {reviewCells.length > 0 && <span className="legend-swatch review"><i />OCR-I updated (hover or Diff to compare)</span>}
        {gridReviewCells.length > 0 && <span className="legend-swatch sanitized"><i />Auto-sanitized cell (hover for reason)</span>}
      </div>
    )}
    {assistStatus && assistStatus !== 'applied' && <Alert severity="warning" sx={{ mb: 1, py: 0.25 }}>
      Handwriting assist did not replace this table ({assistStatus.replaceAll('_', ' ')}); the original grid was kept.
    </Alert>}

    {view === 'original' && hasOriginal
      ? renderGrid(ocrOriginalRows, 'original')
      : view === 'candidate' && hasCandidate
        ? renderGrid(alternativeRows, 'candidate')
        : rows?.length
          ? renderGrid(rows, view === 'diff' ? 'diff' : 'final')
          : <p>{fallbackText || 'No table cells were returned.'}</p>}
  </article>;
}

function DiagnosticsStrip({ result, onSelectPage }) {
  const [expanded, setExpanded] = useState(null);
  const diag = result.diagnostics || {};
  const emptyPages = diag.empty_pages || [];
  const lowTextPages = diag.low_text_pages || [];
  const pages = result.document?.pages || [];

  const gridReviewItems = useMemo(() => {
    const out = [];
    pages.forEach((pg) => {
      (pg.regions || []).forEach((reg, regIdx) => {
        (reg.grid_review_cells || []).forEach((cell) => {
          out.push({
            page: pg.page_number,
            table: regIdx + 1,
            row: cell.row,
            column: cell.column,
            reason: cell.reason,
            value: cell.cleaned ?? cell.value ?? '',
          });
        });
      });
    });
    return out;
  }, [pages]);

  const warningList = useMemo(
    () => (diag.warnings || []).filter(
      (w) => !['empty_page', 'low_text_vlm_page', 'slow_vlm_page', 'grid_cells_need_review'].includes(w.code),
    ),
    [diag.warnings],
  );
  const chips = [];
  if (emptyPages.length > 0) {
    chips.push({ id: 'empty', label: `${emptyPages.length} empty page${emptyPages.length === 1 ? '' : 's'}`, color: 'warning' });
  }
  if (gridReviewItems.length > 0) {
    chips.push({ id: 'cells', label: `${gridReviewItems.length} cell${gridReviewItems.length === 1 ? '' : 's'} need review`, color: 'primary' });
  }
  if (lowTextPages.length > 0) {
    chips.push({ id: 'lowtext', label: `${lowTextPages.length} low-text page${lowTextPages.length === 1 ? '' : 's'}`, color: 'warning' });
  }
  if (warningList.length > 0) {
    chips.push({ id: 'warnings', label: `${warningList.length} warning${warningList.length === 1 ? '' : 's'}`, color: 'warning' });
  }

  if (!chips.length) return null;

  const toggle = (id) => setExpanded((prev) => (prev === id ? null : id));

  return <div>
    <div className="diag-strip" role="region" aria-label="Extraction diagnostics">
      {chips.map((chip) => (
        <Chip key={chip.id} className="diag-chip" size="small"
          color={chip.color}
          variant={expanded === chip.id ? 'filled' : 'outlined'}
          icon={<WarningAmberRounded sx={{ fontSize: 14 }} />}
          deleteIcon={expanded === chip.id ? <ExpandLessRounded /> : <ExpandMoreRounded />}
          onClick={() => toggle(chip.id)}
          onDelete={() => toggle(chip.id)}
          label={chip.label} />
      ))}
    </div>
    <Collapse in={Boolean(expanded)} unmountOnExit>
      {expanded === 'empty' && <div className="diag-detail-box">
        <strong>No content extracted from {emptyPages.length} {emptyPages.length === 1 ? 'page' : 'pages'} (click to filter):</strong>
        <div className="diag-pill-list">
          {emptyPages.map((pg) => (
            <button type="button" key={pg} className="diag-page-pill" onClick={() => onSelectPage?.(pg)}>
              p.{pg}
            </button>
          ))}
        </div>
      </div>}
      {expanded === 'lowtext' && <div className="diag-detail-box">
        <strong>Low text density detected on {lowTextPages.length} {lowTextPages.length === 1 ? 'page' : 'pages'}:</strong>
        <div className="diag-pill-list">
          {lowTextPages.map((pg) => (
            <button type="button" key={pg} className="diag-page-pill" onClick={() => onSelectPage?.(pg)}>
              p.{pg}
            </button>
          ))}
        </div>
      </div>}
      {expanded === 'cells' && <div className="diag-detail-box">
        <strong>Sanitized or flagged table cells ({gridReviewItems.length}):</strong>
        <ul className="diag-review-list">
          {gridReviewItems.map((item, idx) => (
            <li key={idx}>
              <strong>Page {item.page}</strong> · R{item.row + 1}C{item.column + 1}: {humanizeReason(item.reason)}
              {item.value ? ` — “${String(item.value).slice(0, 48)}${String(item.value).length > 48 ? '…' : ''}”` : ''}
            </li>
          ))}
        </ul>
      </div>}
      {expanded === 'warnings' && <div className="diag-detail-box">
        <strong>Diagnostics warnings:</strong>
        <ul className="diag-review-list">
          {warningList.map((w, idx) => <li key={idx}>{w.message || w.code}</li>)}
        </ul>
      </div>}
    </Collapse>
  </div>;
}

function applyLocalPageTextEdit(doc, pageNumber, newText, showOriginal) {
  if (!doc?.pages) return doc;
  const cleaned = String(newText || '').replace(/\r\n/g, '\n').trim();
  const nextPages = doc.pages.map((pg) => {
    if (pg.page_number !== pageNumber) return pg;
    const regions = [...(pg.regions || [])];
    const textIndices = [];
    regions.forEach((reg, idx) => {
      if (!reg || reg.type === 'table') return;
      if (reg.type === 'figure') {
        const raw = String((showOriginal ? (reg.original_content ?? reg.content) : reg.content) || '').trim();
        if (!raw || raw === '[IMAGE]') return;
      }
      textIndices.push(idx);
    });
    if (textIndices.length > 0) {
      const firstIdx = textIndices[0];
      const dropSet = new Set(textIndices);
      const updated = { ...regions[firstIdx], manually_edited: true };
      if (showOriginal && 'original_content' in updated) {
        updated.original_content = cleaned;
        updated.content = cleaned;
      } else {
        updated.content = cleaned;
      }
      if (updated.type === 'figure') updated.type = 'text';
      const rebuilt = [];
      regions.forEach((reg, idx) => {
        if (idx === firstIdx) {
          if (cleaned) rebuilt.push(updated);
        } else if (!dropSet.has(idx)) {
          rebuilt.push(reg);
        }
      });
      return { ...pg, regions: rebuilt, status: rebuilt.length ? 'ok' : 'empty' };
    }
    if (!cleaned) return pg;
    const nextId = regions.reduce((m, r) => Math.max(m, Number(r?.region_id || 0)), -1) + 1;
    return {
      ...pg,
      status: 'ok',
      regions: [{ region_id: nextId, type: 'text', content: cleaned, manually_edited: true }, ...regions],
    };
  });
  return { ...doc, pages: nextPages };
}

function EditablePageText({ pageNumber, text, onSave, onEditingChange, justified = false }) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(text);
  const [saving, setSaving] = useState(false);
  const inputRef = useRef(null);

  useEffect(() => {
    if (!editing) setDraft(text);
  }, [text, editing]);

  useEffect(() => {
    onEditingChange?.(editing);
    return () => { if (editing) onEditingChange?.(false); };
  }, [editing, onEditingChange]);

  useEffect(() => {
    if (editing && inputRef.current) {
      inputRef.current.focus();
      const len = inputRef.current.value.length;
      inputRef.current.setSelectionRange(len, len);
    }
  }, [editing]);

  const startEdit = () => {
    setDraft(text);
    setEditing(true);
  };

  const cancelEdit = () => {
    setDraft(text);
    setEditing(false);
  };

  const commitSave = async () => {
    if (saving) return;
    if (draft === text) {
      setEditing(false);
      return;
    }
    setSaving(true);
    try {
      await onSave?.(pageNumber, draft);
      setEditing(false);
    } finally {
      setSaving(false);
    }
  };

  if (editing) {
    return <div className="editable-text-box" onKeyDown={(event) => {
      if (event.key === 'Escape') {
        event.stopPropagation();
        cancelEdit();
      } else if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
        event.preventDefault();
        event.stopPropagation();
        commitSave();
      }
    }}>
      <textarea
        ref={inputRef}
        className={`editable-textarea${justified ? ' justified' : ''}`}
        value={draft}
        disabled={saving}
        rows={Math.max(4, Math.min(24, draft.split('\n').length + 2))}
        onChange={(event) => setDraft(event.target.value)}
        aria-label={`Edit extracted text for page ${pageNumber}`}
      />
      <div className="editable-actions">
        <span className="editable-shortcut">Ctrl+Enter to save · Esc to cancel</span>
        <div style={{ display: 'flex', gap: 6 }}>
          <Button size="small" variant="outlined" disabled={saving} onClick={cancelEdit}>
            Cancel
          </Button>
          <Button size="small" variant="contained" disabled={saving}
            startIcon={saving ? <CircularProgress size={13} color="inherit" /> : undefined}
            onClick={commitSave}>
            {saving ? 'Saving…' : 'Save'}
          </Button>
        </div>
      </div>
    </div>;
  }

  return <div className={`editable-view-wrap${justified ? ' justified' : ''}`} onDoubleClick={startEdit} title="Double-click to edit text">
    <p>{text || 'No text regions on this page. Double-click to add text.'}</p>
    <Tooltip title="Edit text (or double-click)">
      <IconButton size="small" className="editable-pencil-btn"
        aria-label={`Edit text for page ${pageNumber}`}
        onClick={(e) => { e.stopPropagation(); startEdit(); }}>
        <EditOutlined sx={{ fontSize: 15 }} />
      </IconButton>
    </Tooltip>
  </div>;
}

function SplitCompareDialog({
  open, pageNumber, pages, previewPages, result, showOriginal, onClose, onChangePage, onSaveText, justified = false,
}) {
  const [zoom, setZoom] = useState(1);
  const [isEditingText, setIsEditingText] = useState(false);

  useEffect(() => {
    setZoom(1);
    setIsEditingText(false);
  }, [pageNumber, open]);

  const pageNumbers = useMemo(() => pages.map((p) => p.page_number), [pages]);
  const currentIdx = pageNumbers.indexOf(pageNumber);
  const pageData = pages.find((p) => p.page_number === pageNumber);

  const previewMatch = useMemo(() => {
    if (!pageNumber || !previewPages?.length) return null;
    const baseName = String(result?.filename || '').toLowerCase();
    return previewPages.find((p) => p.page_number === pageNumber && (!baseName || String(p.filename || '').toLowerCase().includes(baseName)))
      || previewPages.find((p) => p.page_number === pageNumber)
      || null;
  }, [pageNumber, previewPages, result?.filename]);

  const pageText = (pageData?.regions || [])
    .filter((region) => {
      if (region.type === 'table') return false;
      const raw = String((showOriginal ? (region.original_content ?? region.content) : region.content) || '').trim();
      if (!raw) return false;
      if (region.type === 'figure' && (raw === '[IMAGE]' || !raw.replace(/<[^>]+>/g, '').trim())) return false;
      return true;
    })
    .map((region) => (showOriginal ? (region.original_content ?? region.content) : region.content) || '')
    .filter((txt) => txt.trim())
    .join('\n\n');

  const pageTables = (pageData?.regions || [])
    .filter((region) => region.type === 'table')
    .map((region) => ({
      page: pageNumber,
      rows: showOriginal ? (region.original_table_data ?? region.table_data) : region.table_data,
      fallbackText: showOriginal ? (region.original_content ?? region.content) : region.content,
      ocrOriginalRows: (!result?.translation?.target_language || showOriginal) ? region.ocr_original_table_data : null,
      reviewCells: (!result?.translation?.target_language || showOriginal) ? (region.ocr_review_cells || []) : [],
      gridReviewCells: (!result?.translation?.target_language || showOriginal) ? (region.grid_review_cells || []) : [],
      alternativeRows: (!result?.translation?.target_language || showOriginal) ? region.ocr_assist_candidate_table_data : null,
      assistStatus: (!result?.translation?.target_language || showOriginal) ? region.ocr_assist_status : null,
    }));

  return <Dialog open={open} onClose={isEditingText ? undefined : onClose} fullScreen>
    <DialogTitle className="preview-title" sx={{ py: 1, borderBottom: '1px solid var(--border-subtle)' }}>
      <span>Split compare · {result?.filename} · Page {pageNumber}</span>
      <div className="preview-title-actions">
        <Tooltip title="Previous page"><span>
          <IconButton size="small" aria-label="Previous page"
            disabled={currentIdx <= 0}
            onClick={() => onChangePage(pageNumbers[currentIdx - 1])}>
            <ChevronLeftRounded />
          </IconButton>
        </span></Tooltip>
        <Typography variant="caption" className="tabular" sx={{ minWidth: 52, textAlign: 'center' }}>
          {currentIdx >= 0 ? `${currentIdx + 1} / ${pageNumbers.length}` : '—'}
        </Typography>
        <Tooltip title="Next page"><span>
          <IconButton size="small" aria-label="Next page"
            disabled={currentIdx < 0 || currentIdx >= pageNumbers.length - 1}
            onClick={() => onChangePage(pageNumbers[currentIdx + 1])}>
            <ChevronRightRounded />
          </IconButton>
        </span></Tooltip>
        {previewMatch && <>
          <IconButton size="small" aria-label="Zoom out" disabled={zoom <= 0.5}
            onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))))}>
            <ZoomOutRounded />
          </IconButton>
          <span className="preview-zoom-level">{Math.round(zoom * 100)}%</span>
          <IconButton size="small" aria-label="Zoom in" disabled={zoom >= 3}
            onClick={() => setZoom((z) => Math.min(3, Number((z + 0.25).toFixed(2))))}>
            <ZoomInRounded />
          </IconButton>
          <IconButton size="small" aria-label="Reset zoom" disabled={zoom === 1}
            onClick={() => setZoom(1)}>
            <FitScreenRounded />
          </IconButton>
        </>}
        <IconButton size="small" aria-label="Close split compare" onClick={onClose}>
          <CloseRounded />
        </IconButton>
      </div>
    </DialogTitle>
    <DialogContent sx={{ p: 0 }}>
      <div className="split-compare-grid">
        <div className="split-pane split-pane-source">
          {previewMatch ? (
            <img src={previewMatch.image} alt={`Preprocessed page ${pageNumber}`}
              style={{ width: `${Math.round(92 * zoom)}%` }} />
          ) : (
            <Alert severity="info" sx={{ maxWidth: 420, mt: 4 }}>
              Preprocessed source images are kept only during the active upload session. Run “Preview preprocessing” on this file to inspect side-by-side.
            </Alert>
          )}
        </div>
        <div className="split-pane">
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 }}>
            <Typography variant="subtitle2" sx={{ color: 'var(--accent-heading)', m: 0 }}>
              Extracted text · Page {pageNumber}
            </Typography>
            <Typography variant="caption" color="text.secondary">
              Double-click text to edit
            </Typography>
          </div>
          <Paper variant="outlined" sx={{ p: 1.5, mb: 2, bgcolor: 'var(--surface-soft)' }}>
            <EditablePageText
              pageNumber={pageNumber}
              text={pageText}
              onSave={onSaveText}
              onEditingChange={setIsEditingText}
              justified={justified}
            />
          </Paper>
          {pageTables.length > 0 && <>
            <Typography variant="subtitle2" sx={{ mb: 1, color: 'var(--accent-heading)' }}>
              Extracted tables ({pageTables.length})
            </Typography>
            <div className="result-pages-list">
              {pageTables.map((tbl, idx) => (
                <TableCard key={idx} table={tbl} index={idx} onOpenCompare={() => {}} />
              ))}
            </div>
          </>}
        </div>
      </div>
    </DialogContent>
  </Dialog>;
}

const JUSTIFY_STORAGE_KEY = 'onsk.textJustify';

function readInitialJustify() {
  try {
    return window.localStorage.getItem(JUSTIFY_STORAGE_KEY) === '1';
  } catch {
    return false;
  }
}

function Results({ result, languageCatalog, previewPages, onTranslated, onPageTextUpdated, onToast }) {
  const [tab, setTab] = useState('text');
  const [page, setPage] = useState('all');
  const [comparePage, setComparePage] = useState(null);
  const [justified, setJustified] = useState(() => (
    typeof result.document?.justify_text === 'boolean'
      ? result.document.justify_text
      : readInitialJustify()
  ));
  const [savingFormat, setSavingFormat] = useState(false);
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
      gridReviewCells: (!hasTranslation || showOriginal) ? (region.grid_review_cells || []) : [],
      alternativeRows: (!hasTranslation || showOriginal) ? region.ocr_assist_candidate_table_data : null,
      assistStatus: (!hasTranslation || showOriginal) ? region.ocr_assist_status : null,
    })));
  const activeDownloads = showOriginal && result.original_downloads ? result.original_downloads : (result.downloads || []);
  const totalTableCount = result.summary?.table_count ?? pages.reduce(
    (sum, item) => sum + (item.regions || []).filter((region) => region.type === 'table').length,
    0,
  );
  const visibleDownloads = activeDownloads.filter((item) => (
    /\.(docx|pdf)$/i.test(item.filename)
    || (totalTableCount > 0 && /\.xlsx$/i.test(item.filename))
  ));
  const primaryDownload = visibleDownloads.find((item) => /\.docx$/i.test(item.filename)) || visibleDownloads[0];
  const llmStats = result.diagnostics?.llm_correction;
  const llmSummary = result.llm_correction_enabled
    ? (llmStats?.error_blocks > 0
      ? 'LLM offline (regex cleanup applied)'
      : llmStats
        ? `LLM refined ${llmStats.modified_blocks || 0}/${llmStats.attempted_blocks || 0} blocks`
        : 'LLM correction enabled')
    : '';
  const extractionId = result.diagnostics?.extraction_id || result.extraction_id;

  async function handlePostTranslate() {
    if (!extractionId || !postTarget || translating) return;
    setTranslating(true);
    setTranslateError('');
    try {
      const translated = await translateExtraction({
        extractionId,
        targetLanguage: postTarget,
        sourceLanguage: postSource || 'auto',
      });
      onTranslated?.(translated);
      onToast?.('Translation complete.', 'success');
    } catch (exc) {
      setTranslateError(exc.message || 'Translation failed.');
    } finally {
      setTranslating(false);
    }
  }

  async function toggleJustify() {
    if (savingFormat) return;
    const next = !justified;
    setJustified(next);
    try {
      window.localStorage.setItem(JUSTIFY_STORAGE_KEY, next ? '1' : '0');
    } catch {
      // Ignore storage access errors in restricted webviews.
    }
    if (!extractionId) return;
    setSavingFormat(true);
    try {
      const updated = await updateExtractionFormat({
        extractionId,
        justifyText: next,
        targetLanguage: hasTranslation ? result.translation.target_language : null,
      });
      onPageTextUpdated?.({
        downloads: updated.downloads,
        original_downloads: updated.original_downloads,
        document: result.document ? { ...result.document, justify_text: next } : result.document,
      });
      onToast?.(
        next ? 'Justified — Word & PDF updated.' : 'Left-aligned — Word & PDF updated.',
        'success',
      );
    } catch (exc) {
      if (exc?.status === 404 || exc?.status === 405) {
        onToast?.('Updated in view (restart backend to apply Justify to Word/PDF).', 'warning');
      } else {
        onToast?.(exc.message || 'Could not update export alignment.', 'error');
      }
    } finally {
      setSavingFormat(false);
    }
  }

  async function copyText() {
    try {
      await navigator.clipboard.writeText(textPages.filter((item) => item.text)
        .map((item) => page === 'all' && pages.length > 1 ? `Page ${item.page}\n${item.text}` : item.text).join('\n\n'));
      onToast?.('Copied text to clipboard.', 'success');
    } catch {
      onToast?.('Could not copy text. Select it manually or download the Word/PDF report.', 'warning');
    }
  }

  async function handleSavePageText(targetPageNumber, nextText) {
    const viewModeParam = showOriginal ? 'original' : (hasTranslation ? 'translated' : 'original');
    if (extractionId) {
      try {
        const saved = await savePageText({
          extractionId,
          pageNumber: targetPageNumber,
          text: nextText,
          viewMode: viewModeParam,
        });
        onPageTextUpdated?.({
          document: saved.document,
          downloads: saved.downloads,
          summary: saved.summary,
        });
        onToast?.(`Saved Page ${targetPageNumber} — Word & PDF updated.`, 'success');
        return;
      } catch (exc) {
        if (exc?.status === 404 || exc?.status === 405) {
          onPageTextUpdated?.({
            document: applyLocalPageTextEdit(result.document, targetPageNumber, nextText, showOriginal),
          });
          onToast?.('Updated in view (restart backend to save into Word/PDF).', 'warning');
          return;
        }
        onToast?.(exc.message || 'Could not save text edits.', 'error');
        throw exc;
      }
    }
    onPageTextUpdated?.({
      document: applyLocalPageTextEdit(result.document, targetPageNumber, nextText, showOriginal),
    });
    onToast?.(`Updated Page ${targetPageNumber}.`, 'success');
  }

  function handleOpenSplitCompare(targetPage) {
    const resolved = targetPage ?? (page === 'all' ? pages[0]?.page_number : page);
    if (resolved) setComparePage(resolved);
  }

  return <>
    {(llmSummary || hasTranslation) && <div className="result-meta">
      {llmSummary && <span>{llmSummary}</span>}
      {hasTranslation && <span>{llmSummary ? '· ' : ''}{result.translation.source_language_name || result.translation.source_language} → {result.translation.target_language_name || result.translation.target_language}</span>}
    </div>}

    <DiagnosticsStrip result={result} onSelectPage={(pg) => { setPage(pg); setTab('text'); }} />

    {(hasTranslation || (extractionId && targetOptions.length > 0)) && <div className="translation-bar">
      {extractionId && targetOptions.length > 0 && <div className="translate-actions">
        <TextField select size="small" label="From" value={postSource}
          onChange={(event) => setPostSource(event.target.value)} disabled={translating} sx={{ minWidth: 120 }}>
          {sourceOptions.map((lang) => <MenuItem key={lang.code} value={lang.code}>{lang.name}</MenuItem>)}
        </TextField>
        <TextField select size="small" label="Convert to" value={postTarget}
          onChange={(event) => setPostTarget(event.target.value)} disabled={translating} sx={{ minWidth: 140 }}>
          {targetOptions.map((lang) => <MenuItem key={lang.code} value={lang.code}>{lang.name} ({lang.code})</MenuItem>)}
        </TextField>
        <Button size="small" variant="contained" disabled={translating || !postTarget}
          startIcon={translating ? <CircularProgress size={14} color="inherit" /> : <TranslateRounded />}
          onClick={handlePostTranslate}>
          {translating ? 'Converting…' : 'Convert'}
        </Button>
      </div>}
      {hasTranslation && <ToggleButtonGroup size="small" exclusive value={viewMode}
        onChange={(_, val) => { if (val) setViewMode(val); }}
        aria-label="Language view toggle">
        <ToggleButton value="translated">
          Translated ({result.translation.target_language_name || result.translation.target_language})
        </ToggleButton>
        <ToggleButton value="original">
          Original ({result.translation.source_language_name || result.translation.source_language})
        </ToggleButton>
      </ToggleButtonGroup>}
    </div>}
    {translateError && <Alert severity="error" sx={{ mb: 1 }}>{translateError}</Alert>}

    <div className="sticky-results-bar">
      <div className="sticky-bar-top">
        <Tabs value={tab} onChange={(_, value) => setTab(value)} aria-label="Extraction results"
          variant="scrollable" scrollButtons="auto" sx={{ minHeight: 40 }}>
          <Tab label="Text" value="text" id="tab-text" aria-controls="result-panel" />
          <Tab label={`Tables (${result.summary?.table_count ?? tables.length})`} value="tables" id="tab-tables" aria-controls="result-panel" />
          <Tab label={`Exports (${visibleDownloads.length})`} value="exports" id="tab-exports" aria-controls="result-panel" />
        </Tabs>
        {primaryDownload && <Button component="a" href={apiUrl(primaryDownload.path)} download={primaryDownload.filename}
          size="small" variant="outlined" startIcon={<DownloadRounded />}>
          {primaryDownload.kind}
        </Button>}
      </div>
      {tab !== 'exports' && <div className="sticky-controls">
        <TextField select size="small" label="Pages" value={page}
          onChange={(event) => setPage(event.target.value)} sx={{ minWidth: 126 }}>
          <MenuItem value="all">All pages ({pages.length})</MenuItem>
          {pages.map((item) => <MenuItem key={item.page_number} value={item.page_number}>Page {item.page_number}</MenuItem>)}
        </TextField>
        <div className="sticky-controls-right">
          {pages.length > 0 && <Button size="small" variant="outlined" startIcon={<CompareRounded />}
            onClick={() => handleOpenSplitCompare()}>
            Split compare
          </Button>}
          {tab === 'text' && <Tooltip title={justified ? 'Switch back to left-aligned text' : 'Justify extracted text to page width'}>
            <span>
              <Button size="small" variant={justified ? 'contained' : 'outlined'}
                aria-pressed={justified}
                startIcon={savingFormat ? <CircularProgress size={13} color="inherit" /> : <FormatAlignJustifyRounded />}
                disabled={savingFormat || !textPages.some((item) => item.text)}
                onClick={toggleJustify}>
                Justify
              </Button>
            </span>
          </Tooltip>}
          {tab === 'text' && <Button size="small" startIcon={<ContentCopyRounded />}
            disabled={!textPages.some((item) => item.text)} onClick={copyText}>
            Copy text
          </Button>}
        </div>
      </div>}
    </div>

    <div id="result-panel" role="tabpanel" aria-labelledby={`tab-${tab}`}>
      {tab === 'text' && <div className="result-pages-list">
        {textPages.length ? textPages.map((item) => <article className="text-page" key={item.page}>
          <div className="page-card-head">
            <ButtonBase className="page-link-btn" onClick={() => handleOpenSplitCompare(item.page)}
              title={`Open side-by-side compare for page ${item.page}`}>
              Page {item.page}
            </ButtonBase>
            <Typography variant="caption" color="text.secondary">Double-click text to edit</Typography>
          </div>
          <EditablePageText pageNumber={item.page} text={item.text} onSave={handleSavePageText} justified={justified} />
        </article>) : <div className="empty-pane">No pages were returned.</div>}
      </div>}
      {tab === 'tables' && <div className="result-pages-list">
        {tables.length ? tables.map((table, index) => (
          <TableCard key={`${table.page}-${index}`} table={table} index={index}
            onOpenCompare={handleOpenSplitCompare} />
        )) : <div className="empty-pane">No tables detected on the selected pages.</div>}
      </div>}
      {tab === 'exports' && <ExportList downloads={visibleDownloads} onToast={onToast} />}
    </div>

    <SplitCompareDialog
      open={comparePage !== null}
      pageNumber={comparePage}
      pages={pages}
      previewPages={previewPages}
      result={result}
      showOriginal={showOriginal}
      onClose={() => setComparePage(null)}
      onChangePage={setComparePage}
      onSaveText={handleSavePageText}
      justified={justified}
    />
  </>;
}

const DEFAULT_SPLIT_RATIO = 0.39;
const MIN_SPLIT_RATIO = 0.22;
const MAX_SPLIT_RATIO = 0.72;
const SPLIT_STORAGE_KEY = 'onsk.workspaceSplitRatio';
const SPLIT_DIVIDER_PX = 14;
const SPLIT_MIN_PANEL_PX = 260;

function readInitialSplitRatio() {
  try {
    const raw = window.localStorage.getItem(SPLIT_STORAGE_KEY);
    const parsed = Number(raw);
    if (Number.isFinite(parsed) && parsed >= MIN_SPLIT_RATIO && parsed <= MAX_SPLIT_RATIO) {
      return parsed;
    }
  } catch {
    // Ignore storage access errors in restricted webviews.
  }
  return DEFAULT_SPLIT_RATIO;
}

function saveSplitRatio(value) {
  try {
    window.localStorage.setItem(SPLIT_STORAGE_KEY, String(value));
  } catch {
    // Ignore storage access errors in restricted webviews.
  }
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
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [ocrEngine, setOcrEngine] = useState('vl');
  const [autoEngineNote, setAutoEngineNote] = useState('');
  const [llmCorrection, setLlmCorrection] = useState(false);
  const [languageCatalog, setLanguageCatalog] = useState({ ready: false, target_languages: [], source_languages: [] });
  const [targetLanguage, setTargetLanguage] = useState('');
  const [savedExtractions, setSavedExtractions] = useState([]);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [historyQuery, setHistoryQuery] = useState('');
  const [loadingSavedId, setLoadingSavedId] = useState('');
  const [confirmDeleteItem, setConfirmDeleteItem] = useState(null);
  const [deletingSavedId, setDeletingSavedId] = useState('');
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
  const [toast, setToast] = useState({ open: false, message: '', severity: 'info' });
  const [splitRatio, setSplitRatio] = useState(readInitialSplitRatio);
  const [resizingPanels, setResizingPanels] = useState(false);

  const input = useRef(null);
  const inspection = useRef(null);
  const passwordField = useRef(null);
  const manualEngineOverride = useRef(false);
  const workspaceGridRef = useRef(null);
  const splitRatioRef = useRef(splitRatio);
  splitRatioRef.current = splitRatio;
  const dragDepth = useRef(0);
  const submitLock = useRef(false);
  const previewLock = useRef(false);
  const stopController = useRef(null);
  const reconnectedToken = useRef(null);

  const result = results[resultIndex];
  const indicAvailable = Array.isArray(languageCatalog.ocr_engines)
    && languageCatalog.ocr_engines.some((engine) => engine.id === 'indic' && engine.available !== false);
  const pageTotal = selection.reduce((sum, item) => sum + (item.pages || 0), 0);
  const hasUnknownCounts = selection.some((item) => !item.pages);
  const hasProtectedFile = selection.some((item) => item.protected);
  const isRunComplete = Boolean(
    result && !busy && !previewing && progress && progress.value === 100
    && !progress.stopped && !progress.attention && selection.length > 0,
  );

  const showToast = (message, severity = 'info') => {
    setToast({ open: true, message, severity });
  };

  function updateSplitFromClientX(clientX) {
    const rect = workspaceGridRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;
    const usable = rect.width - SPLIT_DIVIDER_PX;
    if (usable <= 0) return;
    const rawPx = clientX - rect.left - SPLIT_DIVIDER_PX / 2;
    const minPx = Math.max(SPLIT_MIN_PANEL_PX, usable * MIN_SPLIT_RATIO);
    const maxPx = Math.min(usable - SPLIT_MIN_PANEL_PX, usable * MAX_SPLIT_RATIO);
    const clampedPx = maxPx >= minPx
      ? Math.min(maxPx, Math.max(minPx, rawPx))
      : usable * DEFAULT_SPLIT_RATIO;
    const next = Number((clampedPx / usable).toFixed(4));
    splitRatioRef.current = next;
    setSplitRatio(next);
  }

  function handleResizerPointerDown(event) {
    if (event.button !== 0) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture?.(event.pointerId);
    setResizingPanels(true);
    updateSplitFromClientX(event.clientX);
  }

  function handleResizerPointerMove(event) {
    if (!resizingPanels) return;
    updateSplitFromClientX(event.clientX);
  }

  function handleResizerPointerUp(event) {
    if (!resizingPanels) return;
    event.currentTarget.releasePointerCapture?.(event.pointerId);
    setResizingPanels(false);
    saveSplitRatio(splitRatioRef.current);
  }

  function handleResizerReset() {
    splitRatioRef.current = DEFAULT_SPLIT_RATIO;
    setSplitRatio(DEFAULT_SPLIT_RATIO);
    saveSplitRatio(DEFAULT_SPLIT_RATIO);
  }

  function handleResizerKeyDown(event) {
    const step = event.shiftKey ? 0.08 : 0.03;
    let next = null;
    if (event.key === 'ArrowLeft') next = Math.max(MIN_SPLIT_RATIO, splitRatioRef.current - step);
    else if (event.key === 'ArrowRight') next = Math.min(MAX_SPLIT_RATIO, splitRatioRef.current + step);
    else if (event.key === 'Home') next = MIN_SPLIT_RATIO;
    else if (event.key === 'End') next = MAX_SPLIT_RATIO;
    else if (event.key === 'Enter' || event.key === ' ') next = DEFAULT_SPLIT_RATIO;
    if (next === null) return;
    event.preventDefault();
    const rounded = Number(next.toFixed(4));
    splitRatioRef.current = rounded;
    setSplitRatio(rounded);
    saveSplitRatio(rounded);
  }

  useEffect(() => {
    if (hasProtectedFile) setAdvancedOpen(true);
  }, [hasProtectedFile]);

  const filteredHistory = useMemo(() => {
    const q = historyQuery.trim().toLowerCase();
    if (!q) return savedExtractions;
    return savedExtractions.filter((item) => (
      String(item.filename || '').toLowerCase().includes(q)
      || String(item.extraction_id || '').toLowerCase().includes(q)
      || String(item.ocr_engine || '').toLowerCase().includes(q)
      || String(item.model || '').toLowerCase().includes(q)
    ));
  }, [savedExtractions, historyQuery]);

  useEffect(() => {
    let active = true;
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 5000);
    readHealth(controller.signal)
      .then((data) => {
        if (active) setHealth({
          status: data.status === 'healthy' ? 'connected'
            : data.status === 'standby' ? 'standby'
              : 'degraded',
        });
      })
      .catch(() => { if (active) setHealth({ status: 'offline' }); })
      .finally(() => window.clearTimeout(timeout));
    readLanguages(controller.signal)
      .then((langs) => { if (active && langs) setLanguageCatalog(langs); })
      .catch(() => {});
    listExtractions(controller.signal)
      .then((data) => {
        if (active && data?.extractions) setSavedExtractions(data.extractions);
      })
      .catch(() => {});
    return () => { active = false; window.clearTimeout(timeout); controller.abort(); };
  }, [refresh]);

  async function handleLoadSavedExtraction(extractionId) {
    if (!extractionId || loadingSavedId || deletingSavedId || busy) return;
    setLoadingSavedId(extractionId);
    setError('');
    try {
      const loaded = await loadExtraction(extractionId);
      setResults([{ ...loaded, selectionPath: loaded.filename }]);
      setResultIndex(0);
      setHistoryOpen(false);
      showToast(`Opened ${extractionId} · ${loaded.filename}`, 'success');
    } catch (exc) {
      setError(exc.message || 'Could not load saved extraction.');
    } finally {
      setLoadingSavedId('');
    }
  }

  async function handleConfirmDeleteExtraction() {
    const target = confirmDeleteItem;
    if (!target || deletingSavedId) return;
    const targetId = target.extraction_id;
    setDeletingSavedId(targetId);
    try {
      await deleteExtraction(targetId);
      setSavedExtractions((prev) => prev.filter((item) => item.extraction_id !== targetId));
      setResults((prev) => {
        const next = prev.filter((entry) => (entry.diagnostics?.extraction_id || entry.extraction_id) !== targetId);
        if (next.length !== prev.length) {
          setResultIndex((idx) => Math.max(0, Math.min(idx, next.length - 1)));
        }
        return next;
      });
      setConfirmDeleteItem(null);
      showToast(`Deleted ${targetId} · ${target.filename}`, 'success');
    } catch (exc) {
      showToast(exc.message || 'Could not delete extraction.', 'error');
    } finally {
      setDeletingSavedId('');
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
      const base = {
        opening: 'Opening PDF',
        waiting: 'Queued for OCR',
        reading: 'Reading PDF pages',
        starting: 'Starting OCR engine',
        extracting: 'Extracting pages',
        grid_ocr: stripInlineCount(ev.detail) || 'Reading bordered tables',
        table_assist: stripInlineCount(ev.detail) || 'Refining handwritten tables',
        layout: 'Organizing extracted content',
        translating: 'Translating',
        exporting: 'Building Word and PDF',
        finalizing: 'Final checks',
      }[ev.phase] || stripInlineCount(ev.detail) || 'Processing PDF';
      return ev.filename ? `${ev.filename} · ${base}` : base;
    };

    const applyActiveEvent = (ev) => {
      const pct = Math.min(99, Math.max(0, Math.floor(100 * (ev.fraction ?? 0))));
      const total = ev.total_pages || null;
      const current = ev.completed_pages || 0;
      setProgress({
        value: pct,
        phase: ev.phase,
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
          phase: stopped ? 'stopped' : failed ? 'failed' : 'completed',
          stopped,
          attention: failed,
          detail: stopped ? 'Extraction stopped from backend'
            : failed ? (data?.detail || 'Extraction failed')
            : `${data?.filename || 'Document'} · Complete (open from History)`,
          extracted: data?.completed_pages || 0,
          total: data?.total_pages || null,
        });
        setRefresh((v) => v + 1);
        return;
      }
      applyActiveEvent(data);
      pollTimer = window.setTimeout(() => pollReconnected(token), data.stop_requested ? 200 : 400);
    };

    readActiveProgress(controller.signal)
      .then((data) => {
        if (!active || !data?.active || !data?.token || submitLock.current) return;
        reconnectedToken.current = data.token;
        setBusy(true);
        if (data.ocr_engine === 'indic' || data.ocr_engine === 'vl') setOcrEngine(data.ocr_engine);
        applyActiveEvent(data);
        if (data.stop_requested) {
          stopProgress(data.token, { force: true }).catch(() => {});
        }
        elapsedTimer = window.setInterval(() => setElapsed((prev) => prev + 1), 1000);
        pollTimer = window.setTimeout(() => pollReconnected(data.token), data.stop_requested ? 200 : 400);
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
    setProgress(null);
    setPreviewReady(false);
    setPreviewPages([]);
    setPreviewProgress('');
    manualEngineOverride.current = false;
    setAutoEngineNote('');
    setOcrEngine('vl');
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
          // Counts are optional; /extract validates the file itself.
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
    const recommendations = [];
    let healthCheckedThisRun = false;
    try {
      for (const [index, item] of selection.entries()) {
        setPreviewProgress(`Preparing ${item.path} (${index + 1}/${selection.length})`);
        const data = await preprocessPreview(item.file, password, undefined, { enableStampRemoval: true });
        if (data?.recommended_engine) {
          recommendations.push(data.recommended_engine);
        }
        completedPreviews.push(...data.pages.map((pg) => ({
          ...pg,
          filename: data.filename || item.path,
          fileId: item.id,
        })));
        setPreviewPages([...completedPreviews]);
      }
      if (!completedPreviews.length) {
        throw new Error('The preprocessing step did not return any page previews.');
      }
      if (!manualEngineOverride.current && recommendations.length > 0) {
        const indicRec = recommendations.find((rec) => rec.engine === 'indic');
        const hasTable = recommendations.some((rec) => rec.has_table);
        const unavailRec = recommendations.find((rec) => rec.reason === 'indic_unavailable');
        if (indicRec && indicAvailable) {
          setOcrEngine('indic');
          const hasDevTable = recommendations.some((rec) => rec.reason === 'devanagari_table' || (rec.engine === 'indic' && rec.has_table));
          const mixed = recommendations.some((rec) => rec.reason === 'mixed_devanagari' || rec.has_latin);
          setAutoEngineNote(
            hasDevTable
              ? 'Auto-selected OCR-I — Marathi/Hindi table detected (you can change this)'
              : mixed
                ? 'Auto-selected OCR-I — Marathi/Hindi + English detected (you can change this)'
                : 'Auto-selected OCR-I — Marathi/Hindi text detected (you can change this)',
          );
        } else if (hasTable) {
          setOcrEngine('vl');
          setAutoEngineNote('Auto-selected OCR-P — table detected (you can change this)');
        } else if (unavailRec) {
          setOcrEngine('vl');
          setAutoEngineNote('Marathi/Hindi detected, but OCR-I is unavailable — using OCR-P');
        } else {
          setOcrEngine('vl');
          setAutoEngineNote('Auto-selected OCR-P — default (you can change this)');
        }
      }
      setPreviewReady(true);
      setPreviewProgress(`Preview ready · ${completedPreviews.length} page${completedPreviews.length === 1 ? '' : 's'}`);
      showToast('Preprocessing preview ready. Click “Run OCR” to extract.', 'info');
    } catch (exception) {
      setError(exception.message || 'Could not create preprocessing preview.');
      setPreviewProgress('');
    } finally {
      previewLock.current = false;
      setPreviewing(false);
    }
  }

  async function handleSubmit(event) {
    if (event?.preventDefault) event.preventDefault();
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

    let healthCheckedThisRun = false;
    try {
      for (const [index, item] of selection.entries()) {
        if (stop.signal.aborted) break;
        const prefix = `File ${index + 1}/${selection.length} · ${item.path}`;
        const fileWork = runPageTotal === null ? 1 : item.pages;
        setProgress({
          value: shownPercent,
          phase: 'uploading',
          detail: `${prefix} · Uploading`,
          extracted: extractedPages,
          total: runPageTotal,
        });
        try {
          const response = await extractPdf(item.file, password, (ev) => {
            const total = ev.total_pages || item.pages || 0;
            const current = Math.max(0, Math.min(ev.completed_pages || 0, total));
            const fraction = Math.min(0.99, Math.max(0, ev.fraction ?? 0));
            const baseDetail = {
              opening: 'Opening PDF',
              waiting: 'Queued for OCR',
              reading: 'Reading PDF pages',
              starting: 'Starting OCR engine',
              extracting: 'Extracting pages',
              grid_ocr: stripInlineCount(ev.detail) || 'Reading bordered tables',
              table_assist: stripInlineCount(ev.detail) || 'Refining handwritten tables',
              layout: 'Organizing extracted content',
              translating: `Translating to ${selectedTargetLang.toUpperCase()}`,
              exporting: 'Building Word and PDF',
              finalizing: 'Final checks',
            }[ev.phase] || stripInlineCount(ev.detail) || 'Processing PDF';
            const indeterminate = Boolean(ev.indeterminate);
            const phaseLabel = ev.phase === 'waiting' ? 'Queued' : 'Starting';
            const engineNote = selectedOcrEngine === 'indic'
              ? ' · OCR-I'
              : useHandwritingTableAssist ? ' · handwriting assist' : '';
            const llmNote = useLlmCorrection ? ' · LLM' : '';
            const detail = ev.phase === 'extracting' ? `${baseDetail}${engineNote}${llmNote}` : baseDetail;
            if (!healthCheckedThisRun && ['extracting', 'grid_ocr', 'table_assist'].includes(ev.phase)) {
              healthCheckedThisRun = true;
              readHealth()
                .then((h) => {
                  setHealth({
                    status: h.status === 'healthy' ? 'connected'
                      : h.status === 'standby' ? 'standby'
                        : 'degraded',
                  });
                })
                .catch(() => {});
            }
            const extractedDisplay = (ev.phase === 'grid_ocr' || ev.phase === 'table_assist')
              ? (item.pages || 0) : current;
            shownPercent = Math.max(shownPercent,
              Math.min(99, Math.floor(100 * (completedWork + fraction * fileWork) / totalWork)));
            setProgress({
              value: shownPercent,
              phase: ev.phase,
              detail: `${prefix} · ${detail}`,
              extracted: extractedPages + extractedDisplay,
              total: runPageTotal,
              indeterminate,
              phaseLabel,
            });
          }, stop.signal, {
            enableLlmCorrection: useLlmCorrection,
            enableHandwritingTableAssist: useHandwritingTableAssist,
            enableStampRemoval: true,
            ocrEngine: selectedOcrEngine,
            targetLanguage: selectedTargetLang,
            justifyText: readInitialJustify(),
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
        phase: stopped ? 'stopped' : issues.length ? 'attention' : 'completed',
        stopped,
        attention: issues.length > 0,
        detail: stopped ? `Extraction stopped · ${completed.length}/${selection.length} files saved`
          : focusPassword && !completed.length && selection.length === 1
            ? 'Password required or incorrect'
            : `${completed.length}/${selection.length} files extracted${issues.length ? ` · ${issues.length} need attention` : ''}`,
        extracted: extractedPages,
        total: runPageTotal,
      });
      if (issues.length) setNotice(issues.join('\n'));
      if (!focusPassword) {
        setPassword('');
        setReveal(false);
      } else {
        setAdvancedOpen(true);
      }
      if (!stopped && !issues.length && completed.length > 0) {
        showToast('Extraction complete.', 'success');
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

  // Keyboard shortcut: Ctrl+Enter / Cmd+Enter runs current primary CTA
  const primaryActionRef = useRef(null);
  primaryActionRef.current = () => {
    if (busy || previewing || !selection.length || historyOpen || previewUrl) return;
    if (previewReady) handleSubmit();
    else handleCreatePreprocessingPreview();
  };

  useEffect(() => {
    const onKeyDown = (event) => {
      if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
        event.preventDefault();
        primaryActionRef.current?.();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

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
        // Polling continues until backend confirms stop.
      }
    }
  }

  const healthLabel = {
    checking: 'Checking',
    offline: 'Offline',
    standby: 'Standby',
    connected: 'Connected',
    degraded: 'Attention',
  }[health.status];

  const advancedBadges = [];
  if (password) advancedBadges.push('Password');
  if (llmCorrection) advancedBadges.push('LLM ON');
  if (targetLanguage) advancedBadges.push(`→ ${targetLanguage.toUpperCase()}`);

  return <div className="shell">
    <header className="topbar">
      <div className="topbar-inner">
        <div className="brand-group">
          <div className="brand-logo-wrap">
            <img src={onskLogo} alt="ONSK — Overseas Network System & Knowledge" className="brand-logo" />
          </div>
          <span className="brand-divider" aria-hidden="true" />
          <div className="brand-titles">
            <h1 id="workspace-title">PDF Extractor</h1>
            <span>Document OCR Workspace</span>
          </div>
        </div>

        <div className="topbar-actions">
          <Tooltip title={health.status === 'standby'
            ? 'OCR engine paused after stop — restarts automatically on next extraction'
            : ''}>
            <div className="server-status" aria-live="polite">
              <span className={`status-dot ${health.status}`} />
              <span className="server-status-label">{healthLabel}</span>
              <Tooltip title="Refresh server status">
                <IconButton size="small" aria-label="Refresh server status"
                  onClick={() => { setHealth({ status: 'checking' }); setRefresh((value) => value + 1); }}>
                  <RefreshRounded fontSize="small" />
                </IconButton>
              </Tooltip>
            </div>
          </Tooltip>
          <Tooltip title="Open extraction history">
            <Button variant="outlined" className="topbar-btn"
              startIcon={<HistoryRounded sx={{ fontSize: 16 }} />}
              onClick={() => setHistoryOpen(true)}>
              <span className="history-label">History</span>
              {savedExtractions.length > 0 && <span className="history-count">{savedExtractions.length}</span>}
            </Button>
          </Tooltip>
          {onToggleTheme && <Tooltip title={themeMode === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}>
            <IconButton size="small" className="theme-toggle"
              aria-label={themeMode === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
              aria-pressed={themeMode === 'dark'}
              onClick={onToggleTheme}>
              {themeMode === 'dark' ? <LightModeRounded fontSize="small" /> : <DarkModeRounded fontSize="small" />}
            </IconButton>
          </Tooltip>}
        </div>
      </div>
    </header>

    <main className="workspace" aria-labelledby="workspace-title">
      <div
        ref={workspaceGridRef}
        className={`workspace-grid${resizingPanels ? ' resizing' : ''}`}
        style={{ '--split-ratio': splitRatio }}
      >
        <Paper component="section" className="panel upload-panel" aria-labelledby="upload-title">
          <div className="panel-heading">
            <span className="section-icon"><CloudUploadOutlined fontSize="small" /></span>
            <div>
              <h2 id="upload-title">Upload document</h2>
              <p>PDFs, scans, or images — 100% offline processing.</p>
            </div>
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
                <div className="file-symbol"><PictureAsPdfOutlined fontSize="small" /></div>
                <strong>Drop PDF or image files here</strong>
                <span className="dropzone-hint">Supports PDF, PNG, JPG, WEBP, BMP &amp; TIFF</span>
                <Button type="button" variant="outlined" size="small"
                  disabled={busy || previewing} onClick={() => input.current?.click()}>
                  Browse files
                </Button>
              </div>

              {hasSelection && <div className="selection-summary">
                {selection.length > 0 && <div className="selection-list" aria-label="Selected files">
                  {selection.map((item) => <div className="selected-file" key={item.id}>
                    <span className="small-icon">
                      {item.isImage ? <ImageOutlined fontSize="small" /> : <PictureAsPdfOutlined fontSize="small" />}
                    </span>
                    <div className="row-label">
                      <strong title={item.path}>{item.path}</strong>
                      <span>
                        {item.pending ? 'Inspecting file…' : <>
                          <FileSize size={item.file.size} />
                          {item.protected ? ' · Password protected' : ''}
                        </>}
                      </span>
                    </div>
                    {item.pages > 0 && <span className="page-count">
                      {number.format(item.pages)} {item.pages === 1 ? 'page' : 'pages'}
                    </span>}
                    <Tooltip title={item.isImage ? 'Preview image' : 'Preview PDF'}>
                      <IconButton size="small" aria-label={`Preview ${item.path}`}
                        onClick={() => setPreviewUrl({
                          url: URL.createObjectURL(item.isImage ? item.file : item.file.slice(0, item.file.size, 'application/pdf')),
                          name: item.path,
                          isImage: item.isImage,
                        })}>
                        <VisibilityOutlined fontSize="small" />
                      </IconButton>
                    </Tooltip>
                  </div>)}
                </div>}
                <div className="selection-actions">
                  <Typography variant="caption" color="text.secondary">
                    {ignored ? `${ignored} unsupported or empty items ignored` : ''}
                  </Typography>
                  <Button type="button" size="small" disabled={busy || previewing} onClick={() => selectFiles([])}>
                    Clear selection
                  </Button>
                </div>
                {!selection.length && <Alert severity="info" sx={{ py: 0.25, fontSize: 12 }}>
                  Choose a non-empty PDF or image file to continue.
                </Alert>}
              </div>}

              <div className="ocr-engine-option">
                <TextField select fullWidth size="small" label="OCR Engine" value={ocrEngine}
                  onChange={(event) => {
                    manualEngineOverride.current = true;
                    setAutoEngineNote('');
                    setOcrEngine(event.target.value);
                  }}
                  disabled={busy || previewing}
                  slotProps={{
                    input: {
                      startAdornment: <InputAdornment position="start"><AutoAwesomeRounded fontSize="small" /></InputAdornment>,
                    },
                  }}>
                  <MenuItem value="vl">OCR-P</MenuItem>
                  <MenuItem value="indic"
                    disabled={Array.isArray(languageCatalog.ocr_engines)
                      && languageCatalog.ocr_engines.some((eng) => eng.id === 'indic' && eng.available === false)}>
                    OCR-I
                  </MenuItem>
                </TextField>
                <Typography variant="caption" color="text.secondary" className="llm-option-note">
                  {autoEngineNote || (ocrEngine === 'indic'
                    ? 'Best for handwritten/typed Marathi, Hindi & English + tables (offline)'
                    : 'Default for Portuguese, multi-column documents, tables & mixed scripts')}
                </Typography>
              </div>

              <div className="advanced-box">
                <ButtonBase className="advanced-toggle" onClick={() => setAdvancedOpen((prev) => !prev)}
                  aria-expanded={advancedOpen}>
                  <span className="advanced-toggle-left">
                    <TuneRounded sx={{ fontSize: 16, color: 'var(--accent-text)' }} />
                    Advanced options
                    {!advancedOpen && advancedBadges.length > 0 && <span className="advanced-badges">
                      {advancedBadges.map((b) => <span className="advanced-badge" key={b}>{b}</span>)}
                    </span>}
                  </span>
                  {advancedOpen ? <ExpandLessRounded fontSize="small" /> : <ExpandMoreRounded fontSize="small" />}
                </ButtonBase>
                <Collapse in={advancedOpen}>
                  <div className="advanced-content">
                    <TextField className="password-field" fullWidth size="small"
                      label="PDF password (optional)"
                      type={reveal ? 'text' : 'password'}
                      value={password}
                      onChange={(event) => {
                        setPassword(event.target.value);
                        setPreviewReady(false);
                        setPreviewPages([]);
                        setPreviewProgress('');
                      }}
                      autoComplete="off"
                      inputRef={passwordField}
                      disabled={busy || previewing}
                      slotProps={{
                        input: {
                          startAdornment: <InputAdornment position="start"><LockOutlined fontSize="small" /></InputAdornment>,
                          endAdornment: <InputAdornment position="end">
                            <IconButton size="small" edge="end" disabled={busy || previewing}
                              aria-label={reveal ? 'Hide password' : 'Show password'}
                              onClick={() => setReveal((value) => !value)}>
                              {reveal ? <VisibilityOffOutlined fontSize="small" /> : <VisibilityOutlined fontSize="small" />}
                            </IconButton>
                          </InputAdornment>,
                        },
                      }} />

                    <div className="llm-option">
                      <div className="llm-option-header">
                        <Tooltip title="Fixes Latin OCR typos using local LLM (slower on CPU; auto-skips non-Latin scripts)" arrow placement="top-start">
                          <FormControlLabel className="llm-option-toggle"
                            control={<Switch size="small" checked={llmCorrection} disabled={busy || previewing}
                              onChange={(event) => setLlmCorrection(event.target.checked)}
                              inputProps={{ 'aria-label': 'LLM OCR Correction' }} />}
                            label="LLM OCR Correction" />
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
                      <TextField select fullWidth size="small"
                        label="Auto-convert on extract (optional)"
                        value={targetLanguage}
                        onChange={(event) => setTargetLanguage(event.target.value)}
                        disabled={busy || previewing}
                        slotProps={{
                          input: {
                            startAdornment: <InputAdornment position="start"><TranslateRounded fontSize="small" /></InputAdornment>,
                          },
                        }}>
                        <MenuItem value="">Original (No conversion)</MenuItem>
                        {(languageCatalog.target_languages || []).map((lang) => (
                          <MenuItem key={lang.code} value={lang.code}>{lang.name} ({lang.code})</MenuItem>
                        ))}
                      </TextField>
                      <Typography variant="caption" color="text.secondary" className="llm-option-note">
                        {(languageCatalog.target_languages || []).length > 0
                          ? 'Convert automatically during extraction, or translate results on the right'
                          : 'Run backend setup_translation_models.py to install offline language packs'}
                      </Typography>
                    </div>
                  </div>
                </Collapse>
              </div>

              {previewPages.length > 0 && <section className="preprocess-preview" aria-label="Preprocessing preview">
                <div className="preview-heading">
                  <div>
                    <strong>Preprocessing preview</strong>
                    <span>{previewProgress || 'Review processed pages before running OCR.'}</span>
                  </div>
                </div>
                <div className="preprocess-preview-grid">
                  {previewPages.map((pg) => <figure className="preprocess-page" key={`${pg.fileId}-${pg.page_number}`}>
                    <ButtonBase className="preprocess-page-open"
                      aria-label={`Enlarge preprocessed page ${pg.page_number} of ${pg.filename}`}
                      onClick={() => {
                        setPreviewZoom(1);
                        setPreviewUrl({
                          url: pg.image,
                          name: `${pg.filename} · Preprocessed page ${pg.page_number}`,
                          downloadName: `${pg.filename.replace(/\.[^.]+$/, '')}_preprocessed_page_${pg.page_number}.jpg`,
                          isImage: true,
                          isPreprocessed: true,
                        });
                      }}>
                      <img src={pg.image} alt="" />
                    </ButtonBase>
                    <figcaption>Page {pg.page_number} · {number.format(pg.width)}×{number.format(pg.height)}</figcaption>
                  </figure>)}
                </div>
              </section>}

              {notice && <Alert severity="warning" className="upload-notice" sx={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere', fontSize: 12 }}>{notice}</Alert>}
              {error && <Alert severity="error" className="upload-notice" sx={{ fontSize: 12 }}>{error}</Alert>}
            </div>

            <div className="upload-controls">
              {progress && <div className={`progress-card ${progress.stopped ? 'progress-stopped' : ''}`} aria-live="polite">
                <div className="progress-top">
                  <strong>{progress.indeterminate ? progress.phaseLabel : `${progress.value}%`}</strong>
                  <span>{formatDuration(elapsed)}</span>
                </div>
                <LinearProgress
                  variant={progress.indeterminate ? 'indeterminate' : 'determinate'}
                  color={progress.attention || progress.stopped || stopping ? 'warning' : progress.value === 100 ? 'success' : 'primary'}
                  value={progress.value}
                  aria-label={progress.indeterminate ? progress.phaseLabel : 'Extraction progress'}
                />
                <div className="progress-detail">
                  <span>{stopping ? 'Stopping backend process…' : progress.detail}</span>
                  <span>{progress.extracted}{progress.total === null ? '' : ` / ${progress.total}`} pages</span>
                </div>
              </div>}

              <div className="upload-action">
                <Button type={previewReady ? 'submit' : 'button'} variant="contained" fullWidth
                  disabled={busy || previewing || !selection.length}
                  onClick={previewReady ? undefined : handleCreatePreprocessingPreview}
                  startIcon={busy || previewing
                    ? <CircularProgress size={16} color="inherit" />
                    : isRunComplete ? <RefreshRounded />
                      : previewReady ? <AutoAwesomeRounded />
                        : <ImageOutlined />}
                  endIcon={busy || isRunComplete ? undefined : <ArrowForwardRounded />}
                  className="extract-button">
                  {busy ? (stopping ? 'Stopping…' : 'Extracting…')
                    : previewing ? 'Preparing preview…'
                      : isRunComplete ? 'Extract again'
                        : previewReady ? 'Run OCR'
                          : 'Preview preprocessing'}
                </Button>
                {busy && <Button type="button" variant="outlined" color="error" startIcon={<StopRounded />}
                  disabled={stopping} onClick={stopExtraction} className="stop-button">
                  {stopping ? 'Stopping…' : 'Stop'}
                </Button>}
                {isRunComplete && <Button type="button" variant="outlined" startIcon={<AddRounded />}
                  onClick={() => selectFiles([])} className="stop-button">
                  New upload
                </Button>}
              </div>
              {selection.length > 0 && !busy && !previewing && <span className="cta-shortcut-hint">
                Tip: press <strong>Ctrl+Enter</strong> to {previewReady ? 'run OCR' : 'preview preprocessing'}
              </span>}
            </div>
          </form>
        </Paper>

        <div
          className={`pane-resizer${resizingPanels ? ' dragging' : ''}`}
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize Upload document and Extraction results panels"
          aria-valuemin={Math.round(MIN_SPLIT_RATIO * 100)}
          aria-valuemax={Math.round(MAX_SPLIT_RATIO * 100)}
          aria-valuenow={Math.round(splitRatio * 100)}
          tabIndex={0}
          title="Drag to resize panels (double-click to reset)"
          onPointerDown={handleResizerPointerDown}
          onPointerMove={handleResizerPointerMove}
          onPointerUp={handleResizerPointerUp}
          onPointerCancel={handleResizerPointerUp}
          onDoubleClick={handleResizerReset}
          onKeyDown={handleResizerKeyDown}
        />

        <Paper component="section" className="panel results-panel" aria-labelledby="results-title" aria-busy={busy}>
          <div className="panel-heading">
            <span className="section-icon"><TextSnippetOutlined fontSize="small" /></span>
            <div style={{ flex: 1, minWidth: 0 }}>
              <h2 id="results-title">Extraction results</h2>
              <p>Inspect text, compare table diffs, translate, and download exports.</p>
            </div>
          </div>

          {results.length > 1 && <TextField select fullWidth size="small" label="Processed file" value={resultIndex}
            onChange={(event) => setResultIndex(Number(event.target.value))} sx={{ mb: 1.5 }}>
            {results.map((item, index) => <MenuItem key={index} value={index}>{item.selectionPath}</MenuItem>)}
          </TextField>}

          {result ? <div className="result-content" tabIndex={0} aria-label="Document results">
            <Results
              key={`${resultIndex}-${result.diagnostics?.extraction_id || ''}`}
              result={result}
              languageCatalog={languageCatalog}
              previewPages={previewPages}
              onToast={showToast}
              onPageTextUpdated={(patch) => {
                setResults((current) => current.map((entry, idx) => (
                  idx === resultIndex
                    ? {
                        ...entry,
                        ...(patch.document ? { document: patch.document } : {}),
                        ...(patch.downloads ? { downloads: patch.downloads } : {}),
                        ...(patch.original_downloads ? { original_downloads: patch.original_downloads } : {}),
                        ...(patch.summary ? { summary: patch.summary } : {}),
                      }
                    : entry
                )));
              }}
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
          </div> : <div className="result-empty">
            <div className="empty-symbol"><DescriptionOutlined /></div>
            <strong>
              {busy ? 'Processing your document'
                : progress?.stopped ? 'Extraction stopped'
                  : progress?.attention ? 'Extraction needs attention'
                    : 'Your results will appear here'}
            </strong>
            <p>
              {busy
                ? (ocrEngine === 'indic'
                  ? `Running OCR-I${llmCorrection ? ' with LLM correction' : ''}.`
                  : `Running OCR-P${llmCorrection ? ' with LLM correction' : ''}.`)
                : progress?.stopped ? 'Select Preview preprocessing or Run OCR to try again.'
                  : progress?.attention ? 'Check the message in the upload panel, then try again.'
                    : 'Upload a PDF or image on the left, or open a previous run from History.'}
            </p>
            {!busy && <div className="format-list">
              <Chip size="small" icon={<TextSnippetOutlined />} label="Text" />
              <Chip size="small" icon={<TableChartOutlined />} label="Tables & Diff" />
              <Chip size="small" icon={<ArrowDownwardRounded />} label="Exports" />
            </div>}
          </div>}
        </Paper>
      </div>
    </main>

    {/* Searchable History Drawer */}
    <Drawer anchor="right" open={historyOpen} onClose={() => setHistoryOpen(false)}>
      <div className="history-drawer-body">
        <div className="history-drawer-head">
          <h2>Extraction history</h2>
          <IconButton size="small" aria-label="Close history" onClick={() => setHistoryOpen(false)}>
            <CloseRounded fontSize="small" />
          </IconButton>
        </div>
        <div className="history-drawer-search">
          <TextField fullWidth size="small" placeholder="Search filename, ID, or engine…"
            value={historyQuery} onChange={(e) => setHistoryQuery(e.target.value)}
            slotProps={{
              input: {
                startAdornment: <InputAdornment position="start"><SearchRounded fontSize="small" /></InputAdornment>,
                endAdornment: historyQuery ? (
                  <InputAdornment position="end">
                    <IconButton size="small" aria-label="Clear search" onClick={() => setHistoryQuery('')}>
                      <CloseRounded sx={{ fontSize: 15 }} />
                    </IconButton>
                  </InputAdornment>
                ) : null,
              },
            }} />
        </div>
        <div className="history-list">
          {filteredHistory.length ? filteredHistory.map((item) => {
            const isIndic = item.ocr_engine === 'indic';
            const isCurrent = result?.diagnostics?.extraction_id === item.extraction_id;
            const isLoading = loadingSavedId === item.extraction_id;
            const isDeleting = deletingSavedId === item.extraction_id;
            return <div key={item.extraction_id} className={`history-item-row ${isCurrent ? 'active' : ''}`}>
              <ButtonBase
                className="history-item-main"
                disabled={Boolean(loadingSavedId) || Boolean(deletingSavedId) || busy}
                onClick={() => handleLoadSavedExtraction(item.extraction_id)}>
                <div className="history-item-title">
                  <strong title={item.filename}>{item.filename}</strong>
                  <span className={`engine-pill ${isIndic ? 'indic' : ''}`} style={{ height: 20, fontSize: 10, padding: '0 7px' }}>
                    {isIndic ? 'OCR-I' : 'OCR-P'}
                  </span>
                </div>
                <div className="history-item-meta">
                  <span>{item.extraction_id}</span>
                  <span>{item.page_count}p</span>
                  {item.table_count > 0 && <span>{item.table_count} tbl</span>}
                  {item.started_at && <span>{formatTimestamp(item.started_at)}</span>}
                  {isLoading && <CircularProgress size={12} />}
                </div>
                {item.translations?.length > 0 && <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
                  {item.translations.map((lang) => (
                    <Chip key={lang} size="small" label={lang.toUpperCase()} sx={{ height: 18, fontSize: 9.5 }} />
                  ))}
                </div>}
              </ButtonBase>
              <Tooltip title="Delete extraction">
                <span>
                  <IconButton
                    size="small"
                    className="history-delete-btn"
                    aria-label={`Delete ${item.extraction_id} ${item.filename}`}
                    disabled={Boolean(loadingSavedId) || Boolean(deletingSavedId) || busy}
                    onClick={() => setConfirmDeleteItem(item)}>
                    {isDeleting
                      ? <CircularProgress size={15} color="inherit" />
                      : <DeleteOutlineRounded fontSize="small" />}
                  </IconButton>
                </span>
              </Tooltip>
            </div>;
          }) : <div className="empty-pane">
            {savedExtractions.length ? 'No matching extractions.' : 'No saved extractions yet.'}
          </div>}
        </div>
      </div>
    </Drawer>

    {/* Confirm Delete Extraction Dialog */}
    <Dialog open={Boolean(confirmDeleteItem)}
      onClose={() => { if (!deletingSavedId) setConfirmDeleteItem(null); }}
      maxWidth="xs" fullWidth>
      <DialogTitle sx={{ fontSize: 16, fontWeight: 700, pb: 1 }}>
        Delete saved extraction?
      </DialogTitle>
      <DialogContent sx={{ pb: 2 }}>
        <Typography variant="body2" color="text.secondary" sx={{ mb: 1 }}>
          This will permanently remove the folder and its exported files from disk:
        </Typography>
        <Paper variant="outlined" sx={{ p: 1.25, bgcolor: 'var(--surface-soft)', mb: 2 }}>
          <Typography variant="body2" fontWeight={650} noWrap title={confirmDeleteItem?.filename}>
            {confirmDeleteItem?.filename}
          </Typography>
          <Typography variant="caption" color="text.secondary" className="tabular">
            {confirmDeleteItem?.extraction_id} · {confirmDeleteItem?.page_count}p
            {confirmDeleteItem?.table_count > 0 ? ` · ${confirmDeleteItem.table_count} tbl` : ''}
          </Typography>
        </Paper>
        <Box sx={{ display: 'flex', justifyContent: 'flex-end', gap: 1 }}>
          <Button variant="outlined" disabled={Boolean(deletingSavedId)}
            onClick={() => setConfirmDeleteItem(null)}>
            Cancel
          </Button>
          <Button variant="contained" color="error"
            disabled={Boolean(deletingSavedId)}
            startIcon={deletingSavedId ? <CircularProgress size={14} color="inherit" /> : <DeleteOutlineRounded />}
            onClick={handleConfirmDeleteExtraction}>
            {deletingSavedId ? 'Deleting…' : 'Delete'}
          </Button>
        </Box>
      </DialogContent>
    </Dialog>

    {/* Preprocessed / Source File Preview Dialog */}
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
      <DialogContent dividers sx={{ p: 0, overflow: previewUrl?.isPreprocessed ? 'auto' : undefined }}>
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

    {/* Subtle Toast Feedback */}
    <Snackbar open={toast.open} autoHideDuration={2600}
      anchorOrigin={{ vertical: 'bottom', horizontal: 'right' }}
      onClose={() => setToast((prev) => ({ ...prev, open: false }))}>
      <Alert severity={toast.severity} variant="filled"
        onClose={() => setToast((prev) => ({ ...prev, open: false }))}
        sx={{ fontSize: 12.5, fontWeight: 600 }}>
        {toast.message}
      </Alert>
    </Snackbar>
  </div>;
}
