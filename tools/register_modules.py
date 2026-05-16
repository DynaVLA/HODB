"""
Standalone module-registration helper.

For users who do not want to import ``hodb`` directly into their
training script. Run::

    python tools/register_modules.py

This injects the five HODB module classes into the
``ultralytics.nn.tasks`` namespace so that any subsequent
``YOLO('cfg/yolo11-HODB.yaml')`` call will resolve the layer types
correctly.

Equivalent to::

    from hodb import register_hodb_modules
    register_hodb_modules()

Useful as a sanity-check or as a one-liner inside notebooks.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hodb import HODB_MODULES, register_hodb_modules


def main():
    register_hodb_modules()
    print('Registered HODB modules into ultralytics.nn.tasks:')
    for name in HODB_MODULES:
        print(f'  - {name}')
    print()
    print('You can now build any HODB-enabled YAML, e.g.:')
    print("    from ultralytics import YOLO")
    print("    model = YOLO('cfg/yolo11-HODB.yaml')")


if __name__ == '__main__':
    main()
