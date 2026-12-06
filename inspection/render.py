"""Draw detections in original media coordinates."""
import cv2

from data.schema import CLASSES

COLORS = ((184, 136, 37), (57, 135, 33), (34, 95, 219), (149, 46, 149))


def render(frame, observations):
    canvas = frame.copy()
    height, width = frame.shape[:2]
    for track, _, item in observations:
        x1, y1, x2, y2 = item.box
        left, top = int(x1 * width), int(y1 * height)
        right, bottom = min(width - 1, int(x2 * width)), min(height - 1, int(y2 * height))
        color = COLORS[CLASSES.index(item.category)]
        cv2.rectangle(canvas, (left, top), (right, bottom), color, 2)
        label = f"{track} {item.category.replace('_', ' ')} {item.confidence:.2f}"
        cv2.putText(canvas, label, (left, max(12, top - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    .48, color, 2, cv2.LINE_AA)
    return canvas
