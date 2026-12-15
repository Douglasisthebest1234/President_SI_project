"""Serve Present AI on http://localhost:8000 (local only)."""
import http.server, os

os.chdir(os.path.dirname(os.path.abspath(__file__)))


class Handler(http.server.SimpleHTTPRequestHandler):
    # Windows can map .js to text/plain, which browsers refuse for modules.
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".js": "text/javascript", ".css": "text/css", ".html": "text/html"}


print("Present AI is running at http://localhost:8000/  (close this window to stop it)")
http.server.ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
