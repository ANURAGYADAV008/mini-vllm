"""Compatibility entrypoint forwarding to the modular mini_vllm package."""

import os
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from mini_vllm.entrypoints.api_server import create_app
    from mini_vllm.entrypoints.cli import main
else:
    from .entrypoints.api_server import create_app
    from .entrypoints.cli import main

__all__ = ["create_app", "main"]

if __name__ == "__main__":
    main()
