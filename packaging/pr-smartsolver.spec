# -*- mode: python ; coding: utf-8 -*-
import os
import sys
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT_DIR = os.path.abspath(os.path.join(SPECPATH, ".."))
BACKEND_DIR = os.path.join(ROOT_DIR, "backend")
ASSETS_DIR = os.path.join(ROOT_DIR, "assets")

APP_NAME = "PR-SmartSolver"
APP_VERSION = "2.1.0"

datas = [
    (os.path.join(ROOT_DIR, "index.html"), "."),
    (os.path.join(ASSETS_DIR, "icon.png"), "assets"),
    (os.path.join(ASSETS_DIR, "icon.ico"), "assets"),
]
datas += collect_data_files("webview")

hiddenimports = [
    # FastAPI / Uvicorn
    "uvicorn",
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "fastapi",
    "pydantic",
    "httpx",
    # Thermodynamics & Plotting
    "CoolProp",
    "CoolProp.CoolProp",
    "numpy",
    "scipy",
    "plotly",
    # LangChain & 4 BYOK providers
    "langchain",
    "langchain_classic",
    "langchain_core",
    "langchain_groq",
    "groq",
    "langchain_google_genai",
    "google.genai",
    "langchain_openai",
    "openai",
    "tiktoken",
    "tiktoken_ext",
    "tiktoken_ext.openai_public",
    "langchain_anthropic",
    "anthropic",
    # Native window
    "webview",
]

if sys.platform.startswith("linux"):
    icon_file = os.path.join(ASSETS_DIR, "icon.png")
    hiddenimports += [
        "webview.platforms.gtk",
        "gi",
        "gi.repository.Gtk",
        "gi.repository.Gdk",
        "gi.repository.GLib",
        "gi.repository.WebKit2",
    ]
elif sys.platform == "win32":
    icon_file = os.path.join(ASSETS_DIR, "icon.ico")
    hiddenimports += [
        "webview.platforms.edgechromium",
        "webview.platforms.winforms",
        "clr",
        "pythonnet",
    ]
    try:
        datas += collect_data_files("clr_loader", include_py_files=False)
    except Exception:
        pass
elif sys.platform == "darwin":
    icon_file = os.path.join(ASSETS_DIR, "icon.icns")
    hiddenimports += [
        "webview.platforms.cocoa",
        "objc",
        "Foundation",
        "AppKit",
        "WebKit",
    ]
else:
    icon_file = None

hiddenimports += collect_submodules("uvicorn.protocols")

a = Analysis(
    [os.path.join(BACKEND_DIR, "main.py")],
    pathex=[BACKEND_DIR],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["matplotlib", "tkinter", "PyQt5", "PyQt6", "PySide6"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=icon_file,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=APP_NAME,
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name=f"{APP_NAME}.app",
        icon=icon_file,
        bundle_identifier="io.github.tonycodemx.prsmartsolver",
        info_plist={
            "CFBundleName": APP_NAME,
            "CFBundleDisplayName": APP_NAME,
            "CFBundleVersion": APP_VERSION,
            "CFBundleShortVersionString": APP_VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "12.0",
        },
    )
