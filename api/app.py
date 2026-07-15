# api/app.py
from flask import Flask
from flask_cors import CORS

def create_app():
    app = Flask(__name__,
                template_folder="templates")  # ← add this
    CORS(app)
    from api.routes import api_bp
    app.register_blueprint(api_bp)
    return app

if __name__ == "__main__":
    app = create_app()
    app.run(host="0.0.0.0", port=5000, debug=False)