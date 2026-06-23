import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# Define fuzzy input variables
vehicles = ctrl.Antecedent(np.arange(0, 31, 1), 'vehicles')
pedestrians = ctrl.Antecedent(np.arange(0, 21, 1), 'pedestrians')
green_time = ctrl.Consequent(np.arange(10, 61, 1), 'green_time')

vehicles['poor'] = fuzz.trimf(vehicles.universe, [0, 0, 10])
vehicles['average'] = fuzz.trimf(vehicles.universe, [5, 15, 25])
vehicles['good'] = fuzz.trimf(vehicles.universe, [20, 30, 30])

pedestrians['poor'] = fuzz.trimf(pedestrians.universe, [0, 0, 5])
pedestrians['average'] = fuzz.trimf(pedestrians.universe, [3, 10, 17])
pedestrians['good'] = fuzz.trimf(pedestrians.universe, [15, 20, 20])

green_time['short'] = fuzz.trimf(green_time.universe, [10, 15, 25])
green_time['medium'] = fuzz.trimf(green_time.universe, [20, 35, 45])
green_time['long'] = fuzz.trimf(green_time.universe, [40, 50, 60])

# Define rules
rules = [
    ctrl.Rule(vehicles['poor'] & pedestrians['poor'], green_time['short']),
    ctrl.Rule(vehicles['poor'] & pedestrians['average'], green_time['short']),
    ctrl.Rule(vehicles['poor'] & pedestrians['good'], green_time['medium']),
    ctrl.Rule(vehicles['average'] & pedestrians['poor'], green_time['medium']),
    ctrl.Rule(vehicles['average'] & pedestrians['average'], green_time['medium']),
    ctrl.Rule(vehicles['average'] & pedestrians['good'], green_time['long']),
    ctrl.Rule(vehicles['good'] & pedestrians['poor'], green_time['long']),
    ctrl.Rule(vehicles['good'] & pedestrians['average'], green_time['long']),
    ctrl.Rule(vehicles['good'] & pedestrians['good'], green_time['long']),
]

green_ctrl = ctrl.ControlSystem(rules)
green_sim = ctrl.ControlSystemSimulation(green_ctrl)

def calculate_green_time(vehicle_count, pedestrian_count):
    green_sim.input['vehicles'] = vehicle_count
    green_sim.input['pedestrians'] = pedestrian_count
    green_sim.compute()
    return green_sim.output['green_time']
