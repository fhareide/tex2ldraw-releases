"""The UI's own window, so nobody has to open a browser.

With pywebview (WebView2 on Windows, WebKit on macOS) the page opens in a
native app window, and closing it stops the server. Without it (Linux without
the GTK/Qt webview libraries, or pywebview not installed) a small Tk window
shows the address, opens the page in the browser and quits. Either way the
settings dialog's folder picker runs through the window's GUI thread: macOS
only allows dialogs on the main thread.
"""
from __future__ import annotations

import os
import queue
import sys
import webbrowser


def run(url: str, app) -> bool:
    """Show a window until it is closed. False if no GUI is available."""
    try:
        if _webview(url, app):
            return True
    except Exception as e:  # the webview backend is missing on this system
        print(f"No app window ({type(e).__name__}: {e}); opening the browser instead", flush=True)
    try:
        import tkinter  # noqa: F401
    except ImportError:
        return False
    webbrowser.open(url)
    _tk(url, app)
    return True


def _webview(url: str, app) -> bool:
    try:
        import webview
    except ImportError:
        return False
    win = webview.create_window("tex2ldraw", url, width=1440, height=920, min_size=(960, 640))
    folder = webview.FileDialog.FOLDER if hasattr(webview, "FileDialog") else webview.FOLDER_DIALOG
    open_file = webview.FileDialog.OPEN if hasattr(webview, "FileDialog") else webview.OPEN_DIALOG

    def pick_folder(start: str | None, title: str | None, zip_file: bool = False) -> str | None:
        """A folder, or with zip_file a .zip (the LDraw library's complete.zip, ldrawunf.zip)."""
        if zip_file:
            start = os.path.dirname(start) if start and os.path.isfile(start) else start
            r = win.create_file_dialog(open_file, directory=start or "", file_types=("Zip files (*.zip)", "All files (*.*)"))
        else:
            r = win.create_file_dialog(folder, directory=start or "")
        return (r[0] if isinstance(r, (list, tuple)) else r) if r else None

    app.pick_folder = pick_folder
    app.quit = win.destroy  # an update starts the new version and closes this one (server.api_update_install)

    def raise_window():
        """To the front, for LDraw Part Studio's Make a print (server.api_inbox)."""
        win.restore()
        win.show()
        win.on_top = True  # Windows only lets a window take the front from the one in front this way
        win.on_top = False

    app.raise_window = raise_window
    if sys.platform == "win32":
        win.events.shown += _match_windows_titlebar
    try:
        webview.start()
    finally:
        app.pick_folder = None
    return True


def _match_windows_titlebar() -> None:
    """Colour the title bar like the page's panels (Windows 11; dark mode from Windows 10 1809)."""
    import ctypes
    import os
    import winreg
    from ctypes import wintypes
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as k:
            light = bool(winreg.QueryValueEx(k, "AppsUseLightTheme")[0])
    except OSError:
        light = True
    user32, found = ctypes.windll.user32, []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def each(hwnd, _):
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == os.getpid() and user32.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True
    user32.EnumWindows(each, 0)
    bgr = lambda rgb: (rgb & 0xFF) << 16 | (rgb & 0xFF00) | rgb >> 16  # COLORREF is 0x00BBGGRR
    panel, text = (0xFFFFFF, 0x1D1F21) if light else (0x202326, 0xE7E8E9)  # --panel / --text in index.html
    for hwnd in found:
        for attr, value in ((20, 0 if light else 1), (34, bgr(panel)), (35, bgr(panel)), (36, bgr(text))):
            v = ctypes.c_int(value)  # DWMWA_USE_IMMERSIVE_DARK_MODE, BORDER_COLOR, CAPTION_COLOR, TEXT_COLOR
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(v), ctypes.sizeof(v))


def _tk(url: str, app) -> None:
    import tkinter as tk
    from tkinter import filedialog, ttk

    root = tk.Tk()
    root.title("tex2ldraw")
    try:  # the app's logo on the control window
        root.iconphoto(True, tk.PhotoImage(file=os.path.join(os.path.dirname(__file__), "static", "icon.png")))
    except tk.TclError:
        pass
    root.resizable(False, False)
    frame = ttk.Frame(root, padding=16)
    frame.pack()
    ttk.Label(frame, text="tex2ldraw is running", font=("TkDefaultFont", 13, "bold")).pack(anchor="w")
    ttk.Label(frame, text=f"The editor opens in your web browser at\n{url}").pack(anchor="w", pady=(4, 12))
    buttons = ttk.Frame(frame)
    buttons.pack(fill="x")
    ttk.Button(buttons, text="Open in browser", command=lambda: webbrowser.open(url)).pack(side="left")
    ttk.Button(buttons, text="Quit", command=root.destroy).pack(side="right")
    ttk.Label(frame, text="Closing this window stops tex2ldraw.", foreground="gray").pack(anchor="w", pady=(12, 0))

    requests: queue.Queue = queue.Queue()

    def pick_folder(start: str | None, title: str | None) -> str | None:
        """Called from a server thread; the dialog itself runs on the Tk thread."""
        done: queue.Queue = queue.Queue()
        requests.put((start, title, done))
        return done.get()

    def poll():
        while not requests.empty():
            start, title, done = requests.get_nowait()
            try:
                root.deiconify()
                root.lift()
                root.attributes("-topmost", True)
                done.put(filedialog.askdirectory(parent=root, initialdir=start or None,
                                                 title=title or "Choose folder") or None)
            except Exception:
                done.put(None)
            finally:
                root.attributes("-topmost", False)
        root.after(100, poll)

    if sys.platform == "darwin":  # clicking the Dock icon brings the window back
        root.createcommand("::tk::mac::ReopenApplication", root.deiconify)
    app.pick_folder = pick_folder
    app.quit = lambda: root.after(0, root.destroy)
    root.after(100, poll)
    try:
        root.mainloop()
    finally:
        app.pick_folder = None
