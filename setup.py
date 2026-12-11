from glob import glob

from setuptools import setup

setup(
    name="rammp_feeding",
    version="0.8.79",
    # rammp_feeding.ramms_ui_tools: the demo's UI toolkit, vendored (its SOURCE names the repo and commit): the meal's
    # picture and the bite's piece view are drawn with it; its fonts (Lexend, SIL OFL) ship with it
    packages=["rammp_feeding", "rammp_feeding.ramms_ui_tools"],
    package_data={"rammp_feeding": ["models/*.onnx", "models/*.pt"],
                  "rammp_feeding.ramms_ui_tools": ["fonts/*.ttf", "fonts/*.txt", "SOURCE"]},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/rammp_feeding"]),
        ("share/rammp_feeding", ["package.xml"]),
        ("share/rammp_feeding/launch", glob("launch/*.py")),
        ("share/rammp_feeding/config", glob("config/*.yaml")),
    ] + [("share/rammp_feeding/config/" + d, glob("config/%s/*.yaml" % d))
         for d in ("bowl", "camera", "food", "utensil", "machines", "kit", "kit/presets")]
      + [("share/rammp_feeding/urdf", glob("tests/arm_*.urdf")),    # (the arm models: rammp kit calc, rammp certify)
         ("share/rammp_feeding/tools", ["tools/host/rammp-dev"])],   # (the host's helper: docs/session-kit.md)
    install_requires=["setuptools"],
    entry_points={"console_scripts": [
        "rammp = rammp_feeding.cli:main",
        "feeding_node = rammp_feeding.engine:main",
        "build_fork_holder_engine = rammp_feeding.fork_holder_model:main",
        "build_bowl_engine = rammp_feeding.bowl_model:main",
    ]},
)
