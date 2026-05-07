import threading

# Shared thread-local camera context.
# Any thread (camera, OCR worker, evidence worker, publisher executor, etc.)
# should set `log_context.camera_name` so log routing can write to the correct file.
log_context = threading.local()

