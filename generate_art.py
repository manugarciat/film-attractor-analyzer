import json
import math
import random
import os

# Definimos dónde guardar los archivos (para que los copies al frontend luego)
OUTPUT_DIR = "generated_art"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_json(filename, data):
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"Generado: {path}")


def generate_rainbow_helix(num_points=500):
    """
    Genera una espiral perfecta que recorre todo el espectro de color.
    """
    data = []
    for i in range(num_points):
        # Ritmo: Una onda senoidal suave (crea bucles redondos)
        # Usamos dos senos con frecuencias diferentes para crear un 'toroide' (dona)
        duration = (math.sin(i * 0.1) * 2) + (math.cos(i * 0.05) * 2) + 5

        # Color: Recorre el espectro de 0 a 360 grados continuamente
        hue = (i * 2) % 360

        # Movimiento: Pulsa como un latido
        motion = (math.sin(i * 0.2) + 1) * 0.5

        data.append({
            "shot_number": i,
            "duration": duration,
            "avg_hue": hue,
            "avg_motion": motion,
            "avg_entropy": 5.0  # Constante
        })
    save_json("art_rainbow_helix.json", data)


def generate_wes_anderson_palette(num_points=300):
    """
    Genera bloques de colores pastel discretos (simulando escenas).
    """
    data = []
    # Paleta estilo Grand Budapest Hotel (Rosa, Cian, Amarillo, Violeta)
    palette = [330, 180, 50, 260]

    current_color_idx = 0

    for i in range(num_points):
        # Cambiamos de color cada 50 'planos'
        if i % 50 == 0:
            current_color_idx = (current_color_idx + 1) % len(palette)

        base_hue = palette[current_color_idx]
        # Añadimos un poquito de ruido para que no sea una línea aburrida
        hue = base_hue + random.uniform(-5, 5)

        # Ritmo: Muy cuadrado y simétrico
        duration = 3.0 + random.uniform(-0.2, 0.2)

        data.append({
            "shot_number": i,
            "duration": duration,
            "avg_hue": hue,
            "avg_motion": 0.2,  # Poco movimiento (estático)
            "avg_entropy": 2.0
        })
    save_json("art_wes_anderson.json", data)


def generate_chaos_noise(num_points=1000):
    """
    Genera ruido puro para probar la capacidad del sistema de manejar caos.
    """
    data = []
    for i in range(num_points):
        # Caminata aleatoria (Random Walk)
        duration = random.uniform(0.1, 5.0)
        hue = random.uniform(0, 360)
        motion = random.uniform(0, 1)

        data.append({
            "shot_number": i,
            "duration": duration,
            "avg_hue": hue,
            "avg_motion": motion,
            "avg_entropy": random.uniform(0, 10)
        })
    save_json("art_chaos.json", data)


if __name__ == "__main__":
    print("Generando arte de datos...")
    generate_rainbow_helix()
    generate_wes_anderson_palette()
    generate_chaos_noise()
    print("¡Listo! Copia los archivos de 'generated_art' a la carpeta 'public' de tu frontend.")