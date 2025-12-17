from datetime import datetime
from database import db 

class Video(db.Model):
    __tablename__ = 'videos'

    # Columnas de la tabla
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(100), nullable=False)
    processed_date = db.Column(db.DateTime, default=datetime.utcnow)
    rose_count = db.Column(db.Integer, nullable=False)
    report_path = db.Column(db.String(200), nullable=True) # Ruta del CSV

    def __repr__(self):
        return f'<Video {self.filename} - Rosas: {self.rose_count}>'

    # Método para convertir los datos a JSON
    def to_dict(self):
        return {
            'id': self.id,
            'filename': self.filename,
            'processed_date': self.processed_date.isoformat(),
            'rose_count': self.rose_count,
            'report_path': self.report_path
        }