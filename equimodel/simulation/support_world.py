from functools import lru_cache
from xml.etree import ElementTree as ET

from .collect import DT
from .scene import robot_template


@lru_cache(maxsize=1)
def fixed_robot():
    xml, files = robot_template(DT, "wide")
    return ET.tostring(xml), files
