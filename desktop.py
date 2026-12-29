"""Dedicated local WebView2 window. No exposed Python API or remote page URLs."""
from pathlib import Path
import sys
import tempfile
import threading

import webview


def show(port):
    if not 1 <= port <= 65535:
        raise ValueError('Invalid local port')
    url = f'http://127.0.0.1:{port}/'
    cache = Path(__file__).resolve().parent / 'cache'
    cache.mkdir(exist_ok=True)
    # pywebview owns and cleans this new, private session folder.
    session = tempfile.mkdtemp(prefix='webview-', dir=cache)
    webview.settings['ALLOW_DOWNLOADS'] = True
    webview.settings['ALLOW_FILE_URLS'] = False
    ready = threading.Event()
    window = webview.create_window(
        'ACP-HybridXStack · Local predictor', url, width=1420, height=940,
        min_size=(680, 520), resizable=True, background_color='#F5F8FC',
    )

    def loaded():
        if ready.is_set():
            return
        if window.evaluate_js("""Boolean(document.querySelector('#submit') &&
                  document.querySelector('#answer .gauge') &&
                  document.querySelector('#plot .chartrow'))"""):
            ready.set()
            print('Predictor interface ready (WebView2).', flush=True)

    def watchdog():
        if not ready.wait(45):
            print(f'Window failed to render. Open {url} in a browser.', flush=True)
            window.destroy()

    window.events.loaded += loaded
    timer = threading.Thread(target=watchdog, daemon=True)
    timer.start()
    webview.start(gui='edgechromium', private_mode=True, storage_path=session)
    return 0 if ready.is_set() else 1


if __name__ == '__main__':
    sys.exit(show(int(sys.argv[1])))

