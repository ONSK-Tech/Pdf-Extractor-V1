# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_data_files
from PyInstaller.utils.hooks import collect_dynamic_libs
from PyInstaller.utils.hooks import collect_submodules
from PyInstaller.utils.hooks import collect_all
from PyInstaller.utils.hooks import copy_metadata

datas = []
binaries = []
hiddenimports = ['api', 'app_paths', 'diagnostics', 'digital_pdf_worker', 'exporters', 'grid_table_ocr', 'indic_ocr', 'layout_sort', 'llm_corrector', 'marathi_postprocessor', 'ocr_engines', 'pdf_extractor', 'pdf_to_images', 'pipeline', 'post_processor', 'table_ocr_assist', 'translator', 'vlm_server', 'uvicorn.logging', 'uvicorn.loops.auto', 'uvicorn.protocols.http.auto', 'uvicorn.protocols.websockets.auto', 'uvicorn.lifespan.on', 'multipart', 'python_multipart', 'pkg_resources', 'tiktoken_ext.openai_public', 'PySide6.QtWebEngineWidgets', 'PySide6.QtWebEngineCore', 'PySide6.QtNetwork', 'PySide6.QtPrintSupport', 'PySide6.QtSvg']
datas += collect_data_files('certifi')
datas += collect_data_files('bs4')
datas += collect_data_files('imagesize')
datas += collect_data_files('shapely')
datas += collect_data_files('tiktoken_ext')
datas += copy_metadata('paddlepaddle')
datas += copy_metadata('paddleocr')
datas += copy_metadata('paddlex')
datas += copy_metadata('PyYAML')
datas += copy_metadata('chardet')
datas += copy_metadata('colorlog')
datas += copy_metadata('filelock')
datas += copy_metadata('huggingface-hub')
datas += copy_metadata('modelscope')
datas += copy_metadata('numpy')
datas += copy_metadata('pandas')
datas += copy_metadata('pillow')
datas += copy_metadata('prettytable')
datas += copy_metadata('py-cpuinfo')
datas += copy_metadata('pydantic')
datas += copy_metadata('requests')
datas += copy_metadata('ruamel.yaml')
datas += copy_metadata('typing-extensions')
datas += copy_metadata('ujson')
datas += copy_metadata('beautifulsoup4')
datas += copy_metadata('einops')
datas += copy_metadata('ftfy')
datas += copy_metadata('imagesize')
datas += copy_metadata('Jinja2')
datas += copy_metadata('latex2mathml')
datas += copy_metadata('lxml')
datas += copy_metadata('opencv-contrib-python')
datas += copy_metadata('openpyxl')
datas += copy_metadata('premailer')
datas += copy_metadata('pyclipper')
datas += copy_metadata('pypdfium2')
datas += copy_metadata('python-bidi')
datas += copy_metadata('regex')
datas += copy_metadata('safetensors')
datas += copy_metadata('scikit-learn')
datas += copy_metadata('scipy')
datas += copy_metadata('sentencepiece')
datas += copy_metadata('shapely')
datas += copy_metadata('tiktoken')
datas += copy_metadata('tokenizers')
datas += copy_metadata('playwright')
datas += copy_metadata('ctranslate2')
datas += copy_metadata('py3langid')
datas += copy_metadata('minisbd')
datas += copy_metadata('sacremoses')
datas += copy_metadata('python-docx')
datas += copy_metadata('pymupdf')
datas += copy_metadata('rapidfuzz')
datas += copy_metadata('fastapi')
datas += copy_metadata('starlette')
datas += copy_metadata('uvicorn')
datas += copy_metadata('openai')
datas += copy_metadata('tqdm')
datas += copy_metadata('python-multipart')
datas += copy_metadata('PySide6')
datas += copy_metadata('onnxruntime')
binaries += collect_dynamic_libs('scipy')
binaries += collect_dynamic_libs('sklearn')
binaries += collect_dynamic_libs('onnxruntime')
hiddenimports += collect_submodules('uvicorn')
hiddenimports += collect_submodules('fastapi')
hiddenimports += collect_submodules('starlette')
hiddenimports += collect_submodules('pydantic')
hiddenimports += collect_submodules('scipy.special')
hiddenimports += collect_submodules('scipy.spatial')
hiddenimports += collect_submodules('scipy.linalg')
hiddenimports += collect_submodules('scipy.ndimage')
hiddenimports += collect_submodules('sklearn')
hiddenimports += collect_submodules('PySide6.QtWebEngineWidgets')
hiddenimports += collect_submodules('PySide6.QtWebEngineCore')
hiddenimports += collect_submodules('PIL')
hiddenimports += collect_submodules('fitz')
tmp_ret = collect_all('paddle')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('paddleocr')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('paddlex')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('playwright')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('pypdfium2')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('pypdfium2_raw')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('ctranslate2')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('minisbd')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('py3langid')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('sacremoses')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('sentencepiece')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('rapidfuzz')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('docx')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('openpyxl')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('pymupdf')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('cv2')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('ftfy')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('latex2mathml')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('einops')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('premailer')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('tiktoken')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('tokenizers')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('pyclipper')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('bidi')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('table_export')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]


a = Analysis(
    ['C:/Users/Nilesh Pawar/OneDrive/Desktop/Kaushik/Pdf-Extractor-V1/backend/launcher.py'],
    pathex=['C:/Users/Nilesh Pawar/OneDrive/Desktop/Kaushik/Pdf-Extractor-V1/backend'],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='ONSKExtractor',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['C:/Users/Nilesh Pawar/OneDrive/Desktop/Kaushik/Pdf-Extractor-V1/backend/installer_assets/onsk.ico'],
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='ONSKExtractor',
)
