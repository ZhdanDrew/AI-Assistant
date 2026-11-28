# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_dynamic_libs, collect_data_files, copy_metadata
from pathlib import Path
import ssl

datas = [('app/assets', 'app/assets')]
runtime_trust = Path(ssl.__file__).with_name('codex-rejected-cas.pem')
if runtime_trust.is_file():
    datas.append((str(runtime_trust), '.'))
for pkg in ('faster_whisper','ctranslate2','tokenizers','huggingface_hub','pyaudiowpatch'):
    datas += collect_data_files(pkg)
for dist in ('faster-whisper','ctranslate2','huggingface-hub','pytesseract','webrtcvad-wheels','tqdm'):
    datas += copy_metadata(dist)
binaries = collect_dynamic_libs('ctranslate2') + collect_dynamic_libs('onnxruntime')
a = Analysis(['main.py'], pathex=[], binaries=binaries, datas=datas,
             hiddenimports=['_webrtcvad','httpcore','websockets.asyncio.client','tokenizers',
                            'pymupdf','PIL._tkinter_finder','pyaudiowpatch._portaudiomodule'],
             excludes=['matplotlib','scipy','torch','tensorflow','tkinter','pandas','IPython','pytest','espeakng_loader'],
             noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz,a.scripts,[],exclude_binaries=True,name='Instant Interview AI',
          console=False,debug=False,strip=False,upx=False)
coll = COLLECT(exe,a.binaries,a.datas,strip=False,upx=False,name='Instant Interview AI')
