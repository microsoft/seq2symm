from setuptools import setup

setup(
    name="seq2symm",
    version="0.1",
    package_dir={"": "src"},
    py_modules=[
        "analyze_results",
        "data_loader",
        "finetune",
        "predict_oligomerization",
        "prepare_datasets",
    ],
    install_requires=[
        "torch",
        "fair-esm",
        "lightning",
        "torchmetrics",
        "biopython",
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
    ],
)

