# serve.py — single-file HTTP server that binds to a specific LAN IP
# Usage: python3 serve.py
# Then on your phone (same Wi-Fi): http://172.20.10.1:8000/

import http.server
import socketserver
import socket
import sys
from datetime import datetime

HOST = "172.20.10.4"   # <-- your requested LAN IP
PORT = 8000

class SimpleHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        now = datetime.utcnow().isoformat() + "Z"
        body = f"""
        <html>
          <head><title>abbs' LAN Server</title></head>
          <body style="font-family:system-ui,Segoe UI,Roboto,Helvetica,Arial,sans-serif;">
            <h1>Reachable on {HOST}:{PORT}</h1>
            <p>Path: {self.path}</p>
            <p>Client: {self.client_address[0]}:{self.client_address[1]}</p>
            <p>Time (UTC): {now}</p>
            <hr>
            <small>Server PID: {os_getpid()}</small>
          </body>
        </html>
        """.encode("utf-8")

        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        # prettier logs
        print("[%s] %s - %s" % (datetime.now().isoformat(), self.client_address[0], fmt % args))

def os_getpid():
    try:
        import os
        return os.getpid()
    except Exception:
        return "unknown"

def check_host_exists(host):
    # quick sanity: ensure the host IP is present on a local interface
    try:
        # create a socket and try to bind -> reveals if IP is local
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind((host, 0))
        s.close()
        return True
    except OSError:
        return False

if __name__ == "__main__":
    if not check_host_exists(HOST):
        print(f"ERROR: This machine does not appear to own {HOST}.")
        print("Check `ipconfig`/`ifconfig` and either assign that IP or use 0.0.0.0 to listen on all interfaces.")
        sys.exit(1)

    try:
        with socketserver.ThreadingTCPServer((HOST, PORT), SimpleHandler) as httpd:
            httpd.allow_reuse_address = True
            sa = httpd.socket.getsockname()
            print(f"Serving HTTP on {sa[0]} port {sa[1]} (http://{sa[0]}:{sa[1]}/) ...")
            print("Press Ctrl-C to stop.")
            httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    except Exception as e:
        print("Failed to start server:", e)
        sys.exit(2)
