# Autor: Genesis Escobar
# Fecha: 17/12/2025
# Versión: 1.0
# Descripción:
#   Controlador principal para el procesamiento de video y detección de objetos (Rosas).
#   Este módulo utiliza Flask Blueprint para organizar los endpoints de la API.
#
#   Responsabilidades:
#   1. Recepción y validación de archivos multimedia.
#   2. Inferencia con IA (YOLO) con lógica de fallback (modelo propio vs pre-entrenado).
#   3. Algoritmo de Tracking y lógica de filtrado híbrido (confianza/tamaño).
#   4. Generación de telemetría visual (Bounding boxes, etiquetas) y reportes CSV.
#   5. Persistencia de resultados en Base de Datos SQL.

import os
import cv2
import pandas as pd
import numpy as np
from flask import Blueprint, request, jsonify, current_app
from werkzeug.utils import secure_filename
from ultralytics import YOLO
from datetime import datetime

# Importamos la capa de persistencia (Base de datos y Modelos ORM)
from database import db
from models.model_video import Video

# Definición del Blueprint.
# Agrupa las rutas bajo el contexto 'processing_bp' para modularizar la aplicación.
processing_bp = Blueprint('processing_bp', __name__)

# --- CONSTANTES DE CONFIGURACIÓN Y CALIBRACIÓN ---
# Umbral de confianza (Confidence Threshold):
# Se requieren detecciones con al menos 60% de probabilidad para ser consideradas válidas.
CONFIDENCE = 0.60

# Resolución de redimensionamiento para la inferencia (Inference Size).
# 900px ofrece mayor precisión en objetos pequeños comparado con el estándar de 640px.
IMG_SIZE = 900

# Factor de conversión Píxel-a-Centímetro.
# Calibrado para una distancia aproximada de 15cm entre la cámara y el objeto.
RATIO_PX_CM_15 = 30.0 

@processing_bp.route('/process_video', methods=['POST'])
def process_video():
    """
    Endpoint transaccional principal.
    Recibe un video, lo analiza frame a frame y devuelve métricas y archivos procesados.
    """
    
    # 1. VALIDACIÓN DEL ARCHIVO (INPUT SANITIZATION)
    # Verificación defensiva para asegurar que la petición contiene los datos necesarios.
    if 'video' not in request.files:
        return jsonify({'error': 'No se envió el archivo de video'}), 400
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({'error': 'Nombre de archivo vacío'}), 400

    # 2. GUARDADO DEL VIDEO ORIGINAL (RAW STORAGE)
    # secure_filename: Elimina caracteres peligrosos para evitar ataques de 'Directory Traversal'.
    filename = secure_filename(file.filename)
    input_path = os.path.join(current_app.config['UPLOAD_FOLDER'], filename)
    file.save(input_path)

    # 3. PREPARACIÓN DE RUTAS DE SALIDA
    # Generación de nombres únicos para evitar colisiones de archivos.
    # Se preparan las rutas para el video renderizado (mp4) y el reporte de datos (csv).
    base_name = os.path.splitext(filename)[0]
    output_video_name = f"{base_name}_ANALIZADO.mp4"
    output_csv_name = f"{base_name}_REPORTE.csv"

    output_video_path = os.path.join(current_app.config['PROCESSED_FOLDER'], output_video_name)
    output_csv_path = os.path.join(current_app.config['PROCESSED_FOLDER'], output_csv_name)

    # 4. CARGA DEL MODELO (IA ENGINE LOADING)
    # Lógica de robustez: Intenta cargar el modelo entrenado ('best.pt').
    # Si falla o no existe, hace fallback a 'yolov8n.pt' para garantizar que el sistema no colapse.
    model_path = os.path.join(os.getcwd(), 'weights', 'best.pt')
    try:
        if os.path.exists(model_path):
            model = YOLO(model_path)
            print(f"Cargando modelo propio: {model_path}")
        else:
            print("AVISO: 'best.pt' no encontrado. Usando 'yolov8n.pt' para pruebas.")
            model = YOLO('yolov8n.pt') 
    except Exception as e:
        return jsonify({'error': f'Error cargando modelo: {str(e)}'}), 500

    # 5. --- LÓGICA DE PROCESAMIENTO (CORE COMPUTER VISION) ---
    
    # Gestión de Estado (State Management):
    # rosas_memory: Diccionario para rastrear el diámetro máximo histórico de cada ID.
    # id_mapping: Mapa para convertir IDs aleatorios de YOLO a una secuencia limpia (1, 2, 3...).
    rosas_memory = {}
    id_mapping = {}
    next_sequential_id = 1

    try:
        # Inicialización del Stream de Video
        video = cv2.VideoCapture(input_path)
        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(video.get(cv2.CAP_PROP_FPS))
        
        # Configuración del Codec (mp4v para compatibilidad estándar)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

        print(f"Procesando video: {filename}...")
        

        while True:
            ret, frame = video.read()
            if not ret:
                break # Fin del archivo de video (EOF)

            # A. TRACKING (Seguimiento de objetos)
            # persist=True: Activa el filtro de Kalman interno para mantener IDs entre frames.
            results = model.track(frame, persist=True, imgsz=IMG_SIZE, conf=CONFIDENCE, verbose=False)

            if results[0].boxes.id is not None:
                # Transferencia de tensores a Numpy Arrays para manipulación
                boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
                raw_track_ids = results[0].boxes.id.cpu().numpy().astype(int)
                confs = results[0].boxes.conf.cpu().numpy()

                for box, raw_id, conf in zip(boxes, raw_track_ids, confs):
                    x1, y1, x2, y2 = box

                    # B. Cálculos Geométricos
                    width_px = x2 - x1
                    height_px = y2 - y1
                    # Promedio de dimensiones para estimar radio
                    radius = (width_px + height_px) / 4
                    # Fotogrametría: Conversión a centímetros
                    diam_cm = 2 * (radius / RATIO_PX_CM_15)

                    # --- C. FILTRO HÍBRIDO (Calidad de Dato) ---
                    # 1. Descarta objetos pequeños con baja confianza (posibles falsos positivos).
                    if diam_cm < 2.0 and conf < 0.90:
                        continue 
                    # 2. Descarta ruido muy pequeño (menos de 0.8 cm).
                    if diam_cm < 0.8:
                        continue

                    # D. Normalización de IDs
                    # Asegura que los IDs mostrados al usuario sean consecutivos (1, 2, 3...)
                    if raw_id not in id_mapping:
                        id_mapping[raw_id] = next_sequential_id
                        next_sequential_id += 1
                    
                    final_id = id_mapping[raw_id]

                    # E. Memoria y Lógica de Máximos
                    # Guardamos la mejor medición (máxima) lograda durante la aparición de la rosa.
                    if final_id not in rosas_memory:
                        rosas_memory[final_id] = {'max_diam_cm': diam_cm, 'frames_visto': 1}
                    else:
                        current_max = rosas_memory[final_id]['max_diam_cm']
                        rosas_memory[final_id]['frames_visto'] += 1
                        if diam_cm > current_max:
                            rosas_memory[final_id]['max_diam_cm'] = diam_cm

                    # --- F. LÓGICA DE DIBUJO (VISUALIZACIÓN) ---
                    diam_to_show = rosas_memory[final_id]['max_diam_cm']
                    
                    # Semáforo de colores: 
                    # Verde (0, 255, 0) si es >= 2.0cm, Naranja (0, 165, 255) si es menor.
                    color = (0, 255, 0) if diam_cm >= 2.0 else (0, 165, 255)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Etiqueta con fondo negro para legibilidad
                    label = f"#{final_id} {diam_to_show:.1f}cm"
                    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(frame, (x1, y1 - 25), (x1 + w, y1), (0, 0, 0), -1)
                    cv2.putText(frame, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # G. HUD (Heads-Up Display)
            # Contador en tiempo real sobre el video
            cv2.putText(frame, f"Rosas: {len(rosas_memory)}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            out.write(frame)

        # Liberación de recursos de video
        video.release()
        out.release()
        print("Procesamiento de video finalizado.")

    except Exception as e:
        return jsonify({'error': f'Error durante el procesamiento de video: {str(e)}'}), 500

    # 6. GENERACIÓN DE REPORTE CSV
    # Transformación de la memoria en RAM a un formato tabular persistente.
    data_list = []
    for r_id in sorted(rosas_memory.keys()):
        datos = rosas_memory[r_id]
        # Filtro final: Solo guardar rosas que aparecieron en más de 1 frame (evita parpadeos/glitch)
        if datos['frames_visto'] > 1:
            data_list.append({
                'ID_Secuencial': r_id,
                'Diametro_Max_cm': round(datos['max_diam_cm'], 2),
                'Frames_Duracion': datos['frames_visto']
            })
    
    if data_list:
        df = pd.DataFrame(data_list)
        df.to_csv(output_csv_path, index=False)
    else:
        # Manejo de caso vacío: CSV con cabeceras pero sin datos.
        pd.DataFrame(columns=['ID', 'Info']).to_csv(output_csv_path)

    # 7. GUARDAR EN BASE DE DATOS (SQLite/ORM)
    # Registro de la transacción en la tabla 'Video'.
    try:
        nuevo_video = Video(
            filename=filename,
            rose_count=len(data_list),
            report_path=output_csv_name
        )
        db.session.add(nuevo_video)
        db.session.commit()
    except Exception as e:
        # Retornamos 200 con warning, ya que el video sí se procesó aunque falló la BD.
        return jsonify({'warning': f'Video procesado pero error guardando en BD: {str(e)}'}), 200

    # 8. RESPUESTA JSON FINAL
    # Entrega de IDs y rutas al cliente para descarga o visualización.
    return jsonify({
        "mensaje": "Video procesado exitosamente",
        "video_id": nuevo_video.id,
        "rosas_detectadas": len(data_list),
        "archivo_video": output_video_name,
        "archivo_reporte": output_csv_name
    }), 200