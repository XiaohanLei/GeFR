import setuptools


setuptools.setup(
    name="online_il",
    version="0.0.1",
    author="XiaohanLei",
    author_email="leixh@mail.ustc.edu.cn",
    description="Online IL for real robot manipulation tasks",
    url="None",
    packages=setuptools.find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
    ],
    python_requires=">=3.8",
    license="MIT",
    install_requires=[
        "numpy",
    ],
)
