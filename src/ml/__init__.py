import sys
import importlib
import logging

args = sys.argv[1:]

# ## logging
# logFormatter = logging.Formatter("%(asctime)s [%(threadName)-12.12s] [%(levelname)-5.5s]  %(message)s")
# rootLogger = logging.getLogger('auto')
# rootLogger.setLevel(logging.INFO)

# consoleHandler = logging.StreamHandler()
# consoleHandler.setFormatter(logFormatter)
# rootLogger.addHandler(consoleHandler)

# fileHandler = logging.FileHandler(args[1])
# fileHandler.setFormatter(logFormatter)
# rootLogger.addHandler(fileHandler)

def run():
    assert len(args) > 0, "Need to provide a run action from the `actions` module."
    assert 'actions' in args[0]
    # slightly unsafe python code execution
    importlib.import_module(args[0])