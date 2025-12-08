import librosa
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
import warnings

warnings.filterwarnings('ignore')

class BioAcousticManifold:
    def __init__(self, dark_mode=True):
        self.sr = 22050
        # Hop length más grande para suavizar la escultura y reducir carga visual
        self.hop_length = 1024  
        self.n_mfcc = 20  # Cantidad de detalles del timbre a capturar
        
        # Estética Cyberpunk/Bioacústica
        self.bg_color = '#000000'
        self.main_color = 'plasma'  # Escala de color vibrante
        self.connection_color = 'rgba(255, 255, 255, 0.15)' # Hilos de la "telaraña"
        
    def process_audio(self, file_path, thinning_factor=2):
        """
        Procesa el audio para convertirlo en una estructura 3D (Manifold).
        thinning_factor: Reduce puntos para que el navegador no colapse con la animación.
        """
        print(f"🔮 Analizando espectro y timbre de: {file_path}...")
        y, sr = librosa.load(file_path, sr=self.sr)
        
        # 1. Extraer la "Huella Dactilar" del sonido (MFCCs)
        # Esto captura la textura de la voz, no solo el tono.
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self.n_mfcc, hop_length=self.hop_length)
        
        # Extraer métricas de "Brillo" para colorear (Centroide y Energía)
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=self.hop_length)[0]
        rms = librosa.feature.rms(y=y, hop_length=self.hop_length)[0]
        
        # Transponer para tener (muestras, características)
        data_features = mfccs.T
        
        # Normalizar datos
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data_features)
        
        # 2. REDUCCIÓN DIMENSIONAL (La Magia)
        # Convertimos las 20 dimensiones del sonido en 3 coordenadas espaciales (X, Y, Z)
        # Esto crea la "forma" orgánica donde sonidos similares se agrupan.
        pca = PCA(n_components=3)
        manifold_3d = pca.fit_transform(data_scaled)
        
        # Crear DataFrame
        df = pd.DataFrame(manifold_3d, columns=['x', 'y', 'z'])
        df['time'] = librosa.frames_to_time(range(len(df)), sr=sr, hop_length=self.hop_length)
        df['centroid'] = centroid[:len(df)]
        df['rms'] = rms[:len(df)]
        
        # Normalizar RMS para usarlo como tamaño/intensidad
        df['rms_norm'] = MinMaxScaler().fit_transform(df[['rms']])
        
        # Reducir puntos para visualización (Downsampling)
        self.df = df.iloc[::thinning_factor].reset_index(drop=True)
        print(f"✨ Estructura generada con {len(self.df)} nodos acústicos.")
        
    def compute_connections(self, k_neighbors=3, distance_threshold=2.0):
        """
        Genera la "red" o telaraña. Conecta puntos que suenan similar 
        aunque estén lejos en el tiempo (Recurrence Plot 3D).
        """
        print("🕸️ Tejiendo conexiones de similitud espectral...")
        coords = self.df[['x', 'y', 'z']].values
        
        # Usamos KNN para encontrar puntos cercanos en el espacio 3D (sonidos similares)
        nbrs = NearestNeighbors(n_neighbors=k_neighbors, algorithm='ball_tree').fit(coords)
        distances, indices = nbrs.kneighbors(coords)
        
        edge_x = []
        edge_y = []
        edge_z = []
        
        # Crear las líneas de conexión
        for i in range(len(coords)):
            for j in range(1, k_neighbors): # Empezamos en 1 para ignorar el punto a sí mismo
                neighbor_idx = indices[i][j]
                dist = distances[i][j]
                
                # Solo conectar si están razonablemente cerca (similitud fuerte)
                # y no son vecinos temporales inmediatos (para evitar redundancia con la línea principal)
                if dist < distance_threshold and abs(i - neighbor_idx) > 5:
                    edge_x.extend([coords[i, 0], coords[neighbor_idx, 0], None])
                    edge_y.extend([coords[i, 1], coords[neighbor_idx, 1], None])
                    edge_z.extend([coords[i, 2], coords[neighbor_idx, 2], None])
                    
        self.edges = (edge_x, edge_y, edge_z)
        print(f"🔗 Conexiones generadas.")

    def render_sculpture(self, output_file='vocal_sculpture.html'):
        """
        Genera la visualización interactiva final con rotación automática.
        """
        edge_x, edge_y, edge_z = self.edges
        
        fig = go.Figure()
        
        # 1. Dibujar las "Cuerdas" (Conexiones de similitud)
        fig.add_trace(go.Scatter3d(
            x=edge_x, y=edge_y, z=edge_z,
            mode='lines',
            line=dict(color=self.connection_color, width=1),
            hoverinfo='none',
            name='Spectral Echoes'
        ))
        
        # 2. Dibujar la Trayectoria Principal (El hilo del tiempo)
        fig.add_trace(go.Scatter3d(
            x=self.df['x'], y=self.df['y'], z=self.df['z'],
            mode='lines',
            line=dict(color='#ffffff', width=2, opacity=0.5),
            name='Time Path'
        ))
        
        # 3. Dibujar los Nodos (Eventos Sonoros)
        # El color depende del "Centroide" (Agudeza) y el tamaño del "RMS" (Volumen)
        fig.add_trace(go.Scatter3d(
            x=self.df['x'], y=self.df['y'], z=self.df['z'],
            mode='markers',
            marker=dict(
                size=self.df['rms_norm'] * 15 + 2, # Tamaño dinámico
                color=self.df['centroid'],         # Color por frecuencia
                colorscale=self.main_color,
                opacity=0.9,
                showscale=True,
                colorbar=dict(title="Frecuencia (Hz)", x=0.9)
            ),
            text=[f"Time: {t:.1f}s" for t in self.df['time']],
            name='Voice Nodes'
        ))
        
        # Configuración de Cámara y Estilo
        camera = dict(
            eye=dict(x=1.5, y=1.5, z=1.5) # Posición inicial zoom out
        )
        
        fig.update_layout(
            title="<b>BIOACOUSTIC MANIFOLD</b><br><span style='font-size:10px'>PCA Projection of MFCCs</span>",
            template="plotly_dark",
            paper_bgcolor=self.bg_color,
            plot_bgcolor=self.bg_color,
            scene=dict(
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
                zaxis=dict(visible=False), # Ocultar ejes para look artístico
                aspectmode='cube'
            ),
            scene_camera=camera,
            margin=dict(l=0, r=0, b=0, t=40)
        )
        
        # Nota: Para lograr el efecto de "giro constante" al abrir, 
        # Plotly WebGL permite rotación manual. Para video automático se requiere renderizado frame a frame.
        print(f"💾 Guardando escultura en {output_file}...")
        fig.write_html(output_file)

# --- SIMULACIÓN DE EJECUCIÓN ---
if __name__ == "__main__":
    # Crear audio sintético complejo para probar la "forma"
    import soundfile as sf
    sr = 22050
    t = np.linspace(0, 20, sr*20)
    
    # Simulación: Una conversación donde dos tonos se alternan y a veces se superponen
    # Esto debería crear dos "clusters" o bucles principales en el espacio 3D
    voice_a = np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 0.2 * t) > 0) # Voz grave
    voice_b = np.sin(2 * np.pi * 500 * t) * (np.sin(2 * np.pi * 0.3 * t + 1) > 0) # Voz aguda
    noise = np.random.normal(0, 0.05, len(t))
    audio_mix = voice_a + voice_b + noise
    
    sf.write('complex_conversation.wav', audio_mix, sr)
    
    # Ejecutar visualizador
    viz = BioAcousticManifold()
    viz.process_audio('complex_conversation.wav', thinning_factor=3) # Thinning=3 para hacerlo ligero
    viz.compute_connections(k_neighbors=2, distance_threshold=1.5)
    viz.render_sculpture('escultura_voz_3d.html')