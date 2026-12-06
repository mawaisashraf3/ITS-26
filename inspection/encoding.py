"""Write original-resolution annotated images or sampled H.264 video."""
from contextlib import contextmanager

import cv2
import imageio_ffmpeg


def png(path, frame):
    ok, encoded = cv2.imencode(".png", frame)
    if not ok:
        raise OSError("PNG encoding failed.")
    path.write_bytes(encoded.tobytes())


@contextmanager
def mp4(path, fps, first_frame):
    h, w = first_frame.shape[:2]
    writer = imageio_ffmpeg.write_frames(str(path), (w + w % 2, h + h % 2), fps=fps,
                                         codec="libx264", pix_fmt_in="bgr24", macro_block_size=1,
                                         output_params=["-movflags", "+faststart"])
    try:
        writer.send(None)

        def append(frame):
            if frame.shape[:2] != (h, w):
                raise ValueError("Video resolution changed during decoding.")
            padded = cv2.copyMakeBorder(frame, 0, h % 2, 0, w % 2, cv2.BORDER_CONSTANT)
            writer.send(padded.tobytes())
        yield append
    finally:
        writer.close()
    if not path.is_file() or path.stat().st_size == 0:
        raise OSError("MP4 encoding produced no output.")
