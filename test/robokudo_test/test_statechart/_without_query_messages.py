"""
Start the ordinary RGB-D imports in a fresh interpreter without query messages.
"""

# %% Standalone imports
import sys
from importlib import import_module

sys.modules["robokudo_msgs"] = None
import_module("robokudo.scripts.statechart_main")
import_module("robokudo.descriptors.analysis_engines.statechart_rgbd_demo")
