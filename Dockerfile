FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Create a simple web server that runs on port 7860
RUN echo 'from http.server import HTTPServer, BaseHTTPRequestHandler\nimport json\n\nclass Handler(BaseHTTPRequestHandler):\n    def do_GET(self):\n        if self.path == "/":\n            self.send_response(200)\n            self.send_header("Content-type", "application/json")\n            self.end_headers()\n            response = {"status": "Web Automation OpenEnv Running", "version": "1.0"}\n            self.wfile.write(json.dumps(response).encode())\n        else:\n            self.send_response(404)\n            self.end_headers()\n    def log_message(self, format, *args):\n        pass\n\nif __name__ == "__main__":\n    import sys\n    sys.path.insert(0, "/app")\n    server = HTTPServer(("0.0.0.0", 7860), Handler)\n    print("OpenEnv Web Automation Server running on port 7860")\n    server.serve_forever()\n' > server.py

CMD ["python", "server.py"]