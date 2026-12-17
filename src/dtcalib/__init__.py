"""dtcalib -- calibration of a SUMO-based digital twin of a road network
from time series of traffic measurements.

Package layout (logical decomposition required by the technical brief):

* observations  -- Observation Data Module (read, clean, normalise, replay)
* mapping       -- Detector Mapping (real detector -> SUMO edge/lane/loop)
* scenario      -- Scenario / Network Module (ready SUMO model of the corridor)
* simulation    -- Simulation Runner (SUMO control via TraCI / libsumo)
* calibration   -- Calibration Engine + strategies (A: none, B: baseline, C: proposed)
* evaluation    -- Evaluation Module (RMSE, RMSPE, GEH, MAE)
* experiments   -- Experiment Runner (identical runs for different strategies)
* results       -- Results Module (parameters, metrics, tables, figures)
"""

__version__ = "1.0.0"
