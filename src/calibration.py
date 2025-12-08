from collections import deque
from statistics import mean, pstdev
from typing import Deque, Optional, Tuple


class AudioCalibrator:
    """Mantiene una línea base dinámica y calcula z-scores por ventana.

    Usamos una cola fija para capturar la dinámica local y evitar que un
    “hablador fuerte” dispare falsos positivos: el z-score compara contra
    la propia historia reciente del hablante.
    """

    def __init__(self, window_size: int):
        """Inicializa el calibrador.

        Args:
            window_size: Número de muestras históricas a mantener.
        """
        self.window_size = max(1, window_size)
        self._history: Deque[float] = deque(maxlen=self.window_size)

    def _safe_stats(self) -> Tuple[float, float]:
        """Devuelve media y desviación estándar poblacional.

        Returns:
            (mu, sigma): Media y desviación estándar; sigma=0 si no hay datos.
        """
        if not self._history:
            return 0.0, 0.0
        mu = mean(self._history)
        sigma = pstdev(self._history)
        return mu, sigma

    def get_normalized_score(self, current_value: Optional[float]) -> float:
        """Calcula z-score respecto a la historia y actualiza el buffer.

        Args:
            current_value: Valor actual (ej. RMS o pitch) a normalizar.

        Returns:
            Z-score calculado; 0.0 en arranque en frío o sigma=0.
        """
        if current_value is None:
            current_value = 0.0

        mu, sigma = self._safe_stats()
        if sigma == 0:
            z_score = 0.0
        else:
            z_score = (current_value - mu) / sigma

        # Actualizar después de calcular para usar la línea base previa
        self._history.append(current_value)
        return z_score
