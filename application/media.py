"""Annotate still images and convert video frames to browser-compatible H.264."""
from collections import Counter
import math
from pathlib import Path
import tempfile

import cv2
import imageio_ffmpeg


def classify(result):
    return Counter(result.names[index] for index in result.boxes.cls.int().tolist())


def annotate_video(payload, suffix, predict, progress):
    counts = Counter()
    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp) / f"input{suffix}"
        output = Path(temp) / "annotated.mp4"
        source.write_bytes(payload)
        capture = cv2.VideoCapture(str(source))
        writer = None
        processed = 0
        try:
            if not capture.isOpened():
                raise ValueError("The uploaded video could not be decoded.")
            fps = capture.get(cv2.CAP_PROP_FPS)
            fps = fps if math.isfinite(fps) and fps > 0 else 25.0
            total = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                result = predict(frame)
                annotated = result.plot()
                height, width = annotated.shape[:2]
                if writer is None:
                    writer = imageio_ffmpeg.write_frames(
                        str(output), (width + width % 2, height + height % 2),
                        fps=fps, codec="libx264", pix_fmt_in="bgr24",
                        macro_block_size=1, output_params=["-movflags", "+faststart"])
                    writer.send(None)
                padded = cv2.copyMakeBorder(annotated, 0, height % 2, 0, width % 2,
                                            cv2.BORDER_CONSTANT)
                writer.send(padded.tobytes())
                counts.update(classify(result))
                processed += 1
                if total > 0:
                    progress(min(processed / total, 1.0))
        finally:
            capture.release()
            if writer is not None:
                writer.close()
        if not processed or not output.is_file() or not output.stat().st_size:
            raise ValueError("The video did not yield an annotated output.")
        return output.read_bytes(), dict(counts)
