import os
from flask import Flask
from database import db  
from models.model_video import Video 

from controllers.processing_controller import processing_bp

def create_app():
    app = Flask(__name__)

    # --- CONFIGURACIÓN ---
    basedir = os.path.abspath(os.path.dirname(__file__))
    

    app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(basedir, 'rosas.db')
    app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
    
    # Carpetas de subida y resultados
    app.config['UPLOAD_FOLDER'] = os.path.join(basedir, 'uploads')
    app.config['PROCESSED_FOLDER'] = os.path.join(basedir, 'processed')

 
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['PROCESSED_FOLDER'], exist_ok=True)

    # --- INICIALIZACIÓN DE BD ---
    db.init_app(app)

    with app.app_context():
        db.create_all()
        print("Base de datos conectada y tablas verificadas.")

    # --- REGISTRAR BLUEPRINTS ---
    app.register_blueprint(processing_bp, url_prefix='/api')

    # --- RUTAS / ENDPOINTS ---
    @app.route('/')
    def home():
        return "API de Conteo de Rosas - Funcionando v1.0"

    return app

# Punto de entrada principal
if __name__ == '__main__':
    app = create_app()
    app.run(debug=True, port=5000)