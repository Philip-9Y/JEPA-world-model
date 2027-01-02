"""Interactive demo software for JEPA-Grasp (training app + real-time control app).

Two independent entry points:
  python -m experiments.demo.train_app   # model training dashboard
  python -m experiments.demo.app         # real-time interactive control app

The live path never reads recorded action traces as control. See app.py and engine.py.
"""
