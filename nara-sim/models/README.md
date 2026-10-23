# Detector visual

YOLOX-s COCO, distribuição ONNX do OpenCV Zoo (Apache-2.0).
Origem: https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox

Instalar: `bash nara-sim/tools/download_detector.sh`.
Pesos ficam fora do Git. SHA-256 validado pelo instalador.

Este modelo é um baseline real, não treinado para o museu NARA. COCO inclui
cadeira, mesa e computador portátil, mas não porta nem bebedouro. Objetos CAD
sem textura podem não ser reconhecidos. Ausência de detecção não significa
espaço livre. O detector nunca autoriza movimento.

A implementação `ObjectDetector` aceita RGB e retorna caixas normalizadas,
rótulo, score e proveniência. Um detector ajustado com imagens rotuladas da
ZED simulada pode substituir este backend. Separar treino/validação/teste por
trajetória e cenário, não por frames consecutivos, para evitar vazamento.

Portas continuam no detector geométrico RGB-D existente. A interpretação de
cômodos combina histórico VLM e evidências do detector; não conta objetos
como prova automática da identidade do lugar.
