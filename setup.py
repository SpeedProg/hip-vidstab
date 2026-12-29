# The wheel ships a prebuilt library that is loaded with ctypes. It therefore depends on the
# platform, but not on the Python version. setuptools cannot express this in pyproject.toml.
from setuptools import Distribution, setup
from wheel.bdist_wheel import bdist_wheel


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


class BinaryWheel(bdist_wheel):
    def get_tag(self):
        return "py3", "none", super().get_tag()[2]


setup(distclass=BinaryDistribution, cmdclass={"bdist_wheel": BinaryWheel})
