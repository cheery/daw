"""Lightweight browser multitrack DAW client (WebAudio + waveforms + piano roll + pins) over daw-core."""
from .server import DawWebApp, create_server, main

__all__ = ["DawWebApp", "create_server", "main"]
