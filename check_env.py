import sys

print("--- VERIFICANDO ENTORNO ---")
print(f"Ejecutando con Python en: {sys.executable}")

try:
    print("\n1. Probando Flask...", end="")
    from flask import Flask
    print(" OK")
except ImportError as e:
    print(f" ERROR: {e}")

try:
    print("2. Probando SQLAlchemy (Base de Datos)...", end="")
    from flask_sqlalchemy import SQLAlchemy
    print(" OK")
except ImportError as e:
    print(f" ERROR: {e}")

try:
    print("3. Probando OpenCV (Imágenes)...", end="")
    import cv2
    print(f" OK (Versión: {cv2.__version__})")
except ImportError as e:
    print(f" ERROR: {e}")

try:
    print("4. Probando Ultralytics (YOLO - IA)...", end="")
    from ultralytics import YOLO
    print(" OK")
except ImportError as e:
    print(f" ERROR: {e}")

print("\n------------------------------------------------")
print("Si todos dicen OK, tu entorno está listo para trabajar.")