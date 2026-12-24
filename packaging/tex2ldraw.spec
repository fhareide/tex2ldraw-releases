# PyInstaller spec for the standalone app:  pyinstaller packaging/tex2ldraw.spec
# Windows: dist/tex2ldraw.exe (one file). macOS: dist/tex2ldraw.app. Linux: dist/tex2ldraw (one file).
import os
import sys

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
    import tomllib
    VERSION = tomllib.load(f)["project"]["version"]
datas = [(os.path.join(ROOT, "tex2ldraw", "data"), os.path.join("tex2ldraw", "data")),
         (os.path.join(ROOT, "tex2ldraw", "ui", "static"), os.path.join("tex2ldraw", "ui", "static")),
         (os.path.join(ROOT, "LICENSE"), "."), (os.path.join(ROOT, "CREDITS.md"), ".")]

# What asks LEGO's Builder app is a built program of its own, lego-bridge (packaging/get_lego_bridge.py),
# put in as it is: lego_program.installed() finds it. Its own needs stay out, should they be installed here.
NOT_SHIPPED = ["UnityPy", "texture2ddecoder", "etcpak", "astc_encoder", "fmod_toolkit",
               "pyfmodex", "tpk_ar", "archspec"]
BRIDGE = os.path.join(SPECPATH, "build", "lego-bridge")
PRIVATE = [os.path.join(ROOT, *p) for p in (("samples",), ("tex2ldraw", "data", "builder_parts.json.gz"),
                                            ("tex2ldraw", "data", "builder_sets.json"))]
if os.path.isdir(BRIDGE) and not os.environ.get("TEX2LDRAW_WITHOUT_LEGO"):
    if gone := [p for p in PRIVATE if not os.path.exists(p)]:
        raise SystemExit(f"Not here: {', '.join(gone)}. Run packaging/get_lego_bridge.py again")
    bridge = Tree(BRIDGE, prefix="lego-bridge")
    datas.append((PRIVATE[0], "samples"))  # config.SAMPLES: next to the tex2ldraw package
elif os.environ.get("TEX2LDRAW_WITHOUT_LEGO"):
    bridge = []
else:
    raise SystemExit("No lego-bridge to put in the app: run packaging/get_lego_bridge.py first, "
                     "or set TEX2LDRAW_WITHOUT_LEGO=1 for an app that can't ask LEGO's Builder app")

from PyInstaller.utils.hooks import collect_all, copy_metadata
datas += copy_metadata("tex2ldraw")  # so tex2ldraw.__version__ resolves in the frozen app
binaries, hidden = [], ["tex2ldraw.ui.window", "tex2ldraw.cli_tool", "tex2ldraw.handover"]

# keyring finds its backends (Windows Credential Manager, macOS Keychain) through entry points
from PyInstaller.utils.hooks import collect_submodules
datas += copy_metadata("keyring")
hidden += collect_submodules("keyring.backends")

# text recognition (Options.text): onnxruntime's native libraries; fontTools is imported lazily and
# loads its font tables by name
d, b, h = collect_all("onnxruntime")
datas += d
binaries += b
hidden += h + collect_submodules("fontTools.ttLib.tables") + ["fontTools.pens.basePen", "fontTools.pens.boundsPen"]

# whole sets as LDraw models are a developer feature (config.developer): not shipped. A local build
# for yourself can have them: TEX2LDRAW_WITH_SETS=1 pyinstaller ... (on, unless TEX2LDRAW_DEV=0)
DEV_ONLY = ["tex2ldraw.set_model", "tex2ldraw.set_assembly", "tex2ldraw.set_flex", "tex2ldraw.set_check",
            "tex2ldraw.set_stickers", "tex2ldraw.set_prints"]
WITH_SETS = os.environ.get("TEX2LDRAW_WITH_SETS", "").strip() not in ("", "0", "false", "no", "off")
a = Analysis([os.path.join(SPECPATH, "launcher.py")], pathex=[ROOT], datas=datas, binaries=binaries,
             hiddenimports=hidden + (DEV_ONLY if WITH_SETS else []),
             runtime_hooks=[os.path.join(SPECPATH, "rthook_dev.py")] if WITH_SETS else [],
             excludes=["pytest", "matplotlib", *NOT_SHIPPED, *([] if WITH_SETS else DEV_ONLY)])
# of tex2ldraw's own metadata only the version is needed, not the lists of its source files
a.datas = [t for t in a.datas if not (t[0].startswith("tex2ldraw") and "-info" in t[0]
                                      and os.path.basename(t[0]) not in ("METADATA", "PKG-INFO"))]
pyz = PYZ(a.pure)

if sys.platform == "darwin":
    exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="tex2ldraw", console=False)
    coll = COLLECT(exe, a.binaries, a.datas, bridge, name="tex2ldraw")
    app = BUNDLE(coll, name="tex2ldraw.app", bundle_identifier="no.hareide.tex2ldraw",
                 icon=os.path.join(SPECPATH, "icon.icns"),
                 info_plist={"CFBundleName": "Tex2LDraw", "CFBundleDisplayName": "Tex2LDraw",
                             "CFBundleShortVersionString": VERSION,
                             "NSHighResolutionCapable": True})
else:
    exe = EXE(pyz, a.scripts, a.binaries, a.datas, bridge, [], name="tex2ldraw",
              console=False, upx=False, runtime_tmpdir=None,
              icon=os.path.join(ROOT, "tex2ldraw", "ui", "static", "icon.ico"))
