"""Every VSS signal of one car.

There are three kinds of values:

- Those of the drive follow the motion of the car: speed, wheels, brakes, steering, motor or
  engine, battery or fuel, position, the cars around it.
- The others hold a plausible value: doors, seats, climate, radio, tyres, driver, weather.
- What the car does not have is None: an electric car has no engine and an empty seat has nobody.

Every third car has a petrol engine and an automatic gearbox; the others are electric.

Actuators can be set with :meth:`VssCar.order`. That changes the car's data, and what follows
from it: opening a door moves its position to 100. It does not change how the car drives; the
traffic simulator does that.
"""

import math
import random
import threading
from datetime import UTC, datetime

from vehicle_sim.fleet import Batch
from vehicle_sim.geo import LocalOrigin
from vehicle_sim.sumo import Trip
from vehicle_sim.vehicle_model import AIR_DENSITY, GRAVITY, VehicleParameters
from vehicle_sim.vss_catalogue import catalogue, find, matching

CAR = VehicleParameters()
WHEEL_M = 0.334  # radius of a 235/45 R18
FRONT = 0.4  # share of the front motor
MOTOR_GEAR = 9.0
CELLS = 96
NET_KWH, TANK_L = 72.0, 50.0
KWH_PER_KM, L_PER_100KM = 0.16, 7.0  # for the range, until there is a drive to tell from
REGEN_W = 50_000.0
GEARS, FINAL = (4.7, 3.1, 2.1, 1.65, 1.25, 1.0), 3.2
SHIFT_KMH = (15, 27, 40, 55, 75)
IDLE_RPM = 800.0
AIR_C = 18.0
PARKED_AFTER_S = 12.0
SEATS = ("Row1.DriverSide", "Row1.PassengerSide", "Row2.DriverSide", "Row2.Middle",
         "Row2.PassengerSide")  # fmt: skip
UNITS = ("Central", "FrontLeft", "FrontRight", "RearLeft1", "RearLeft2", "Trunk")
AUTO = "auto"  # gives an actuator back to the car

# What holds still. A later line wins over an earlier one.
STILL: dict[str, object] = {
    "**.PowerOptimizeLevel": 0,
    "PowerOptimizeLevel": 0,
    # Driver assistance
    "ADAS.*.IsEnabled": True,
    "ADAS.ObstacleDetection.*.*.IsEnabled": True,
    "ADAS.ObstacleDetection.*.*.WarningType": "UNDEFINED",
    "ADAS.CruiseControl.IsEnabled": False,
    "ADAS.CruiseControl.AdaptiveIntervalSet": 2,
    "ADAS.CruiseControl.AdaptiveDistanceSet": 30.0,
    "ADAS.ActiveAutonomyLevel": "SAE_0",
    "ADAS.SupportedAutonomyLevel": "SAE_2",
    "ADAS.ESC.RoadFriction.LowerBound": 80.0,
    "ADAS.ESC.RoadFriction.MostProbable": 90.0,
    "ADAS.ESC.RoadFriction.UpperBound": 100.0,
    # Body
    "Body.BodyType": "Sedan",
    "Body.*.Switch": "INACTIVE",
    "Body.Trunk.*.Switch": "INACTIVE",
    "Body.Trunk.*.IsLocked": True,
    "Body.Lights.LightSwitch": "AUTO",
    "Body.Lights.Brake.IsActive": "INACTIVE",
    "Body.Windshield.*.WasherFluid.Level": 80,
    "Body.Windshield.*.Wiping.Mode": "OFF",
    "Body.Windshield.*.Wiping.System.Mode": "STOP_HOLD",
    "Body.Windshield.*.Wiping.System.IsPositionReached": True,
    "Body.Windshield.*.Wiping.WiperWear": 15,
    # Cabin
    "Cabin.AirQuality.CO2": 650.0,
    "Cabin.AirQuality.NO2": 12.0,
    "Cabin.AirQuality.Ozone": 15.0,
    "Cabin.AirQuality.PM1": 4.0,
    "Cabin.AirQuality.PM25": 6.0,
    "Cabin.AirQuality.PM10": 10.0,
    "Cabin.AirQuality.TVOC": 90.0,
    "Cabin.Convertible.Status": None,
    "Cabin.Door.*.*.IsLocked": True,
    "Cabin.**.Switch": "INACTIVE",
    "Cabin.DriverPosition": "LEFT",
    "Cabin.HVAC.IsAirConditioningActive": True,
    "Cabin.HVAC.Station.*.*.AirDistribution": "MIDDLE",
    "Cabin.HVAC.Station.*.*.FanSpeed": 30,
    "Cabin.HVAC.Station.*.*.Temperature": 21.0,
    "Cabin.HVAC.Station.Row3.**": None,
    "Cabin.HVAC.Station.Row4.**": None,
    "Cabin.Infotainment.HMI.Brightness": 70.0,
    "Cabin.Infotainment.HMI.CurrentLanguage": "de-DE",
    "Cabin.Infotainment.HMI.DateFormat": "DD_MM_YYYY",
    "Cabin.Infotainment.HMI.DayNightMode": "DAY",
    "Cabin.Infotainment.HMI.DisplayOffDuration": 60,
    "Cabin.Infotainment.HMI.DistanceUnit": "KILOMETERS",
    "Cabin.Infotainment.HMI.EVEconomyUnits": "KILOWATT_HOURS_PER_100_KILOMETERS",
    "Cabin.Infotainment.HMI.EVEnergyUnits": "KILOWATT_HOURS",
    "Cabin.Infotainment.HMI.FontSize": "STANDARD",
    "Cabin.Infotainment.HMI.FuelEconomyUnits": "LITERS_PER_100_KILOMETERS",
    "Cabin.Infotainment.HMI.FuelVolumeUnit": "LITER",
    "Cabin.Infotainment.HMI.IsScreenAlwaysOn": True,
    "Cabin.Infotainment.HMI.SpeedUnit": "KILOMETERS_PER_HOUR",
    "Cabin.Infotainment.HMI.TemperatureUnit": "C",
    "Cabin.Infotainment.HMI.TimeFormat": "HR_24",
    "Cabin.Infotainment.HMI.TirePressureUnit": "BAR",
    "Cabin.Infotainment.Media.Action": "PLAY",
    "Cabin.Infotainment.Media.Played.PlaybackRate": 1.0,
    "Cabin.Infotainment.Media.Played.Source": "DAB",
    "Cabin.Infotainment.Media.Volume": 25,
    "Cabin.Infotainment.Navigation.GuidanceVoice": "STANDARD_FEMALE",
    "Cabin.Infotainment.Navigation.Map.IsAutoScaleModeUsed": True,
    "Cabin.Infotainment.Navigation.Mute": "UNMUTED",
    "Cabin.Infotainment.Navigation.Volume": 40,
    "Cabin.Infotainment.*.Active": "NONE",
    "Cabin.Infotainment.*.Source": "USB",
    "Cabin.Infotainment.SmartphoneProjection.SupportedMode": ["ANDROID_AUTO", "APPLE_CARPLAY"],
    "Cabin.Light.**.Color": "#FFFFFF",
    "Cabin.Light.**.Intensity": 50,
    "Cabin.Light.Spotlight.Row3.**": None,
    "Cabin.Light.Spotlight.Row4.**": None,
    "Cabin.Light.InteractiveLightBar.Effect": "static",
    "Cabin.Light.PerceivedAmbientLight": 80,
    "Cabin.Seat.*.*.Airbag.IsEnabled": True,
    "Cabin.Seat.*.*.Backrest.LumbarHeight": 100,
    "Cabin.Seat.*.*.Backrest.LumbarSupport": 30.0,
    "Cabin.Seat.*.*.Backrest.Recline": 20.0,
    "Cabin.Seat.*.*.Headrest.Height": 40,
    "Cabin.Seat.*.*.Height": 60,
    "Cabin.Seat.*.*.Position": 150,
    "Cabin.Seat.*.*.SeatBeltHeight": 900,
    "Cabin.Seat.*.*.Seating.Length": 480,
    "Cabin.Seat.*.*.Massage.IsAvailable": False,
    "Cabin.Seat.*.*.Massage.Status": "OFF",
    "CargoVolume": 540.0,
    # Chassis
    "Chassis.Axle.*.AxleWidth": 1580,
    "Chassis.Axle.*.TireAspectRatio": 45,
    "Chassis.Axle.*.TireDiameter": 18.0,
    "Chassis.Axle.*.TireWidth": 235,
    "Chassis.Axle.*.TrackWidth": 1580,
    "Chassis.Axle.*.TreadWidth": 215,
    "Chassis.Axle.*.WheelCount": 2,
    "Chassis.Axle.*.WheelDiameter": 18.0,
    "Chassis.Axle.*.WheelWidth": 8.5,
    "Chassis.Axle.*.Wheel.*.Brake.FluidLevel": 95,
    "Chassis.Axle.*.Wheel.*.Brake.PadWear": 20,
    "Chassis.Axle.*.Wheel.*.Tire.WinterStatus": "NON_WINTER",
    "Chassis.ParkingBrake.IsAutoApplyEnabled": True,
    "Chassis.SteeringWheel.Extension": 50,
    "Chassis.SteeringWheel.Tilt": 50,
    "Chassis.Wheelbase": round(CAR.wheelbase_m * 1000),
    "Connectivity.IsConnectivityAvailable": True,
    "ControlUnit.*.Health.Network.*.IsNetworkOK": True,
    "CurbWeight": round(CAR.mass_kg - 75),
    "CurrentLocation.GNSSReceiver.FixType": "THREE_D",
    "CurrentLocation.GNSSReceiver.MountingPosition.X": 1350,
    "CurrentLocation.GNSSReceiver.MountingPosition.Z": 1450,
    "Driver.AttentiveProbability": 95.0,
    "Driver.DistractionLevel": 5.0,
    "Driver.FatigueLevel": 10.0,
    "Driver.IsEyesOnRoad": True,
    "Driver.IsHandsOnWheel": True,
    # Outside: a dry day in summer
    "Exterior.AirPressure": 955.0,
    "Exterior.AirQuality.CO2": 430.0,
    "Exterior.AirQuality.NO2": 18.0,
    "Exterior.AirQuality.Ozone": 35.0,
    "Exterior.AirQuality.PM1": 6.0,
    "Exterior.AirQuality.PM25": 9.0,
    "Exterior.AirQuality.PM10": 16.0,
    "Exterior.AirQuality.TVOC": 60.0,
    "Exterior.AirTemperature": AIR_C,
    "Exterior.Humidity": 55.0,
    "Exterior.LightIntensity": 80.0,
    "Exterior.PrecipitationType": 1,  # none
    "Exterior.RoadObstruction": 9,  # none
    "Exterior.RoadSurfaceCondition": 1,  # dry
    "Exterior.RoadSurfaceContaminant": 5,  # none
    "Exterior.RoadSurfaceTemperature": 24.0,
    "Exterior.VisibilityCondition": 1,  # clear
    "Exterior.VisibilityDistance": 10_000.0,
    "Exterior.WindDirection": 250.0,
    "Exterior.WindSpeed": 2.5,
    "GrossWeight": 2100,
    "Height": 1450,
    "Length": 4700,
    "LowVoltageBattery.NominalCapacity": 60,
    "LowVoltageBattery.NominalVoltage": 12,
    "LowVoltageSystemState": "ON",
    "MaxTowBallWeight": 75,
    "MaxTowWeight": 1500,
    # Limits and targets for the motion: nobody asks for anything
    "MotionManagement.Brake.Axle.*.TorqueDistributionFrictionRightMaximum": 60,
    "MotionManagement.Brake.Axle.*.TorqueDistributionFrictionRightMinimum": 40,
    "MotionManagement.Brake.Axle.*.TorqueElectricMinimum": -1500,
    "MotionManagement.Brake.Axle.*.TorqueFrictionDifferenceMaximum": 500,
    "MotionManagement.Brake.Axle.*.Wheel.*.OmegaUpper": 200,
    "MotionManagement.Brake.Axle.*.Wheel.*.TorqueFrictionMinimum": -3000,
    "MotionManagement.Brake.VehicleForceDistributionFrontMaximum": 75,
    "MotionManagement.Brake.VehicleForceDistributionFrontMinimum": 50,
    "MotionManagement.ElectricAxle.*.RotationalSpeedMaximumLimit": 16_000,
    "MotionManagement.ElectricAxle.*.RotationalSpeedMinimumLimit": -3000,
    "MotionManagement.ElectricAxle.*.TorqueMaximum": 250,
    "MotionManagement.ElectricAxle.*.TorqueMaximumLimit": 250,
    "MotionManagement.ElectricAxle.*.TorqueMinimum": -150,
    "MotionManagement.ElectricAxle.*.TorqueMinimumLimit": -150,
    "MotionManagement.Suspension.Axle.*.Wheel.*.DampingRate": 40,
    "MotionManagement.Suspension.Axle.*.Wheel.*.DampingRateTarget": 40,
    "MotionManagement.Suspension.DampingPrioTarget": 50,
    "MotionManagement.Suspension.RollPrioTarget": 50,
    "MotionManagement.Suspension.RollTorqueDistributionFrontMaximum": 60,
    "MotionManagement.Suspension.RollTorqueDistributionFrontMinimum": 40,
    # Motors, battery, engine and gearbox: what does not apply is taken out further down
    "Powertrain.**.EngineCoolant.Level": "NORMAL",
    "Powertrain.**.EngineCoolant.LifeRemaining": 94_608_000,
    "Powertrain.**.EngineCoolant.Capacity": 5.0,
    "Powertrain.ElectricMotor.*.EngineCode": "SIM-EM",
    "Powertrain.ElectricMotor.Front.MaxPower": round(CAR.peak_power_w * FRONT / 1000),
    "Powertrain.ElectricMotor.Rear.MaxPower": round(CAR.peak_power_w * (1 - FRONT) / 1000),
    "Powertrain.ElectricMotor.Front.MaxRegenPower": round(REGEN_W * FRONT / 1000),
    "Powertrain.ElectricMotor.Rear.MaxRegenPower": round(REGEN_W * (1 - FRONT) / 1000),
    "Powertrain.ElectricMotor.*.MaxTorque": 250,
    "Powertrain.ElectricMotor.*.MaxRegenTorque": 150,
    "Powertrain.TractionBattery.BatteryConditioning.RequestedMode": "INACTIVE",
    "Powertrain.TractionBattery.BatteryConditioning.TargetTemperature": 25.0,
    "Powertrain.TractionBattery.Charging.ChargeLimit": 80,
    "Powertrain.TractionBattery.Charging.Location.*": None,
    "Powertrain.TractionBattery.Charging.TimeToComplete": None,
    "Powertrain.TractionBattery.Charging.MaxPower": 170.0,
    "Powertrain.TractionBattery.Charging.MaximumChargingCurrent.DC": 450.0,
    "Powertrain.TractionBattery.Charging.MaximumChargingCurrent.*": 16.0,
    "Powertrain.TractionBattery.Charging.StartStopCharging": "STOP",
    "Powertrain.TractionBattery.Charging.Temperature": AIR_C,
    "Powertrain.TractionBattery.Charging.Timer.Mode": "INACTIVE",
    "Powertrain.TractionBattery.Charging.ChargingPort.*.SupportedInletTypes": [
        "IEC_TYPE_2_AC", "IEC_TYPE_2_CCS_DC"],
    "Powertrain.TractionBattery.GrossCapacity": 75,
    "Powertrain.TractionBattery.NetCapacity": round(NET_KWH),
    "Powertrain.TractionBattery.Id": "SIM-BATTERY",
    "Powertrain.TractionBattery.ProductionDate": "2026-02-01T00:00:00Z",
    "Powertrain.TractionBattery.IsGroundConnected": True,
    "Powertrain.TractionBattery.IsPowerConnected": True,
    "Powertrain.TractionBattery.MaxVoltage": 403,
    "Powertrain.TractionBattery.NominalVoltage": 350,
    "Powertrain.TractionBattery.StateOfHealth": 97.0,
    "Powertrain.TractionBattery.DCDC.PowerLoss": 40.0,
    "Powertrain.TractionBattery.DCDC.Temperature": 35.0,
    "Powertrain.CombustionEngine.AspirationType": "TURBOCHARGER",
    "Powertrain.CombustionEngine.Bore": 82.5,
    "Powertrain.CombustionEngine.StrokeLength": 92.8,
    "Powertrain.CombustionEngine.CompressionRatio": "10.5:1",
    "Powertrain.CombustionEngine.Configuration": "STRAIGHT",
    "Powertrain.CombustionEngine.Displacement": 1984,
    "Powertrain.CombustionEngine.EngineCode": "SIM-ICE",
    "Powertrain.CombustionEngine.EngineOil.Capacity": 5.0,
    "Powertrain.CombustionEngine.EngineOil.Level": "NORMAL",
    "Powertrain.CombustionEngine.EngineOil.LifeRemaining": 15_768_000,
    "Powertrain.CombustionEngine.EngineOil.PressureStatus": "NORMAL",
    "Powertrain.CombustionEngine.IsRunning": True,
    "Powertrain.CombustionEngine.MaxPower": round(CAR.peak_power_w / 1000),
    "Powertrain.CombustionEngine.MaxTorque": 300,
    "Powertrain.CombustionEngine.NumberOfCylinders": 4,
    "Powertrain.CombustionEngine.NumberOfValvesPerCylinder": 4,
    "Powertrain.FuelSystem.HybridType": "NOT_APPLICABLE",
    "Powertrain.FuelSystem.RefuelPortPosition": ["REAR_RIGHT"],
    "Powertrain.FuelSystem.SupportedFuel": ["E5_95", "E10_95"],
    "Powertrain.FuelSystem.SupportedFuelTypes": ["GASOLINE"],
    "Powertrain.FuelSystem.TankCapacity": TANK_L,
    "Powertrain.Transmission.GearChangeMode": "AUTOMATIC",
    "Powertrain.Transmission.PerformanceMode": "NORMAL",
    "Safety.*": "NONE",
    "Safety.IsFire": False,
    "Safety.IsSubmersed": False,
    "TurningDiameter": 11_600,
    "VehicleIdentification.AcrissCode": "CDAR",
    "VehicleIdentification.BodyType": "Sedan",
    "VehicleIdentification.Brand": "Simulated",
    "VehicleIdentification.MeetsEmissionStandard": "Euro 6",
    "VehicleIdentification.VehicleInteriorColor": "Black",
    "VehicleIdentification.VehicleInteriorType": "Textile",
    "VehicleIdentification.VehicleExteriorColor": "Grey",
    "VehicleIdentification.VehicleSeatingCapacity": 5,
    "VehicleIdentification.WMI": "SIM",
    "VehicleIdentification.*Date": "2026-03-01T00:00:00Z",
    "VehicleIdentification.DateVehicleFirstRegistered": "2026-03-15T00:00:00Z",
    "VehicleIdentification.KnownVehicleDamages": "none",
    "VehicleIdentification.VehicleConfiguration": "simulated",
    "VehicleIdentification.VehicleSpecialUsage": "none",
    "VehicleIdentification.Year": 2026,
    "WidthExcludingMirrors": 1850,
    "WidthFoldedMirrors": 1930,
    "WidthIncludingMirrors": 2090,
}  # fmt: skip

ELECTRIC_ONLY = ("Powertrain.TractionBattery.**", "Powertrain.ElectricMotor.**",
                 "MotionManagement.ElectricAxle.**", "MotionManagement.Brake.VehicleForceElectric*",
                 "MotionManagement.Brake.Axle.*.TorqueElectricMinimum",
                 "Powertrain.AccumulatedBrakingEnergy")  # fmt: skip
PETROL_ONLY = ("Powertrain.CombustionEngine.**", "Powertrain.FuelSystem.**",
               "Powertrain.Transmission.Clutch*")  # fmt: skip
NOBODY_HAS = (
    "Powertrain.CombustionEngine.Diesel*.*", "Powertrain.RangeExtender.**",
    "Powertrain.ElectricMotor.*Left.**", "Powertrain.ElectricMotor.*Right.**",
    "Cabin.Seat.Row1.Middle.**", "Powertrain.Transmission.DiffLock*",
)  # fmt: skip


def _iso(time_us: int) -> str:
    moment = datetime.fromtimestamp(time_us / 1_000_000, UTC)
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _rest(leaf) -> object:
    """The value of a signal that nothing says anything about."""
    if leaf.default is not None:
        return leaf.default
    if leaf.datatype[-1] == "]":
        return []
    if leaf.datatype == "boolean":
        return False
    if leaf.datatype == "string":
        return leaf.allowed[0] if leaf.allowed else ""
    return leaf.fit(0)


class VssCar:
    """``tree`` holds the values as nested dictionaries: ``tree["Vehicle"]["Speed"]``."""

    def __init__(self, number: int, seed: int):
        self.petrol = number % 3 == 0
        self._random = chance = random.Random(f"{seed}/car-{number}/vss")
        self._lock = threading.Lock()  # orders come from another thread
        self.tree: dict = {}
        self._place: dict[str, tuple[dict, str]] = {}  # the dictionary and key of each path
        self.orders: dict[str, object] = {}  # the actuators that someone has set
        self._own: dict[str, object] = {}  # what the car itself would give them
        self._changed: dict[str, object] = {}
        for path, leaf in catalogue().items():
            *branches, name = path.split(".")
            node = self.tree
            for branch in branches:
                node = node.setdefault(branch, {})
            node[name] = _rest(leaf)
            self._place[path] = (node, name)
        for pattern, value in STILL.items():
            self._put(pattern, value)
        self._start(number, chance)
        for pattern in NOBODY_HAS + (ELECTRIC_ONLY if self.petrol else PETROL_ONLY):
            self._put(pattern, None)
        self.missing = {path for path in self._place if self.get(path) is None}
        self._time_s: float | None = None
        self._stopped_s = self._driven_s = self._driven_m = 0.0
        self._kwh_used = self._kwh_back = self._litres = 0.0
        self._gear, self._warm, self._idle_s = 1, 0.0, 0.0

    def get(self, path: str):
        node, name = self._place[path]
        return node[name]

    def _put(self, pattern: str, value) -> None:
        leaves = catalogue()
        for path in matching(pattern):
            if path in self.orders:
                self._own[path] = value
                continue
            node, name = self._place[path]
            fitted = leaves[path].fit(value)
            if node[name] != fitted:
                node[name] = self._changed[path] = fitted

    def _start(self, number: int, chance: random.Random) -> None:
        """What makes this car different from the others."""
        self._odometer_m = chance.uniform(5_000, 90_000) * 1000
        self._soc = chance.uniform(45, 85)
        self._fuel_l = chance.uniform(15, 45)
        self._pulse = chance.uniform(62, 82)
        self._cells = [chance.gauss(0, 0.002) for _ in range(CELLS)]
        self._tires = [chance.gauss(250, 4) for _ in range(4)]
        self._load = {unit: chance.uniform(20, 55) for unit in UNITS}
        seats = SEATS[:1] + tuple(seat for seat in SEATS[1:] if chance.random() < 0.25)
        for seat in ("Row1.Middle", *SEATS):
            if seat in seats:
                self._put(f"Cabin.Seat.{seat}.IsBelted", True)
                self._put(f"Cabin.Seat.{seat}.OccupancyStatus", "OCCUPIED")
                front = seat.startswith("Row1")
                side = {"DriverSide": 370, "Middle": 0, "PassengerSide": -370}[seat.split(".")[1]]
                self._put(f"Occupant.{seat}.HeadPosition.X", 1150 if front else 350)
                self._put(f"Occupant.{seat}.HeadPosition.Y", side)
                self._put(f"Occupant.{seat}.HeadPosition.Z", 1150)
            else:
                self._put(f"Cabin.Seat.{seat}.OccupancyStatus", "EMPTY")
                self._put(f"Occupant.{seat}.**", None)
        self._put("CurrentOverallWeight", CAR.mass_kg + 75 * (len(seats) - 1))
        self._put("VehicleIdentification.VIN", f"SIM{number:014d}")
        self._put("VehicleIdentification.LicensePlate", f"SIM-{number}")
        self._put("VehicleIdentification.Model", "Petrol car" if self.petrol else "Electric car")
        self._put("EmissionsCO2", 165 if self.petrol else 0)
        self._put("Powertrain.Type", "COMBUSTION" if self.petrol else "ELECTRIC")
        gearbox = "Powertrain.Transmission"
        self._put(f"{gearbox}.Type", "AUTOMATIC")
        self._put(f"{gearbox}.GearCount", len(GEARS) if self.petrol else 1)
        self._put(f"{gearbox}.DriveType",
                  "FORWARD_WHEEL_DRIVE" if self.petrol else "ALL_WHEEL_DRIVE")  # fmt: skip
        self._put(f"{gearbox}.IsElectricalPowertrainEngaged", not self.petrol)
        self._put(f"{gearbox}.TorqueDistribution",
                  -100 if self.petrol else round((1 - 2 * FRONT) * 100))  # fmt: skip

    # What someone wants

    def order(self, name: object, value: object) -> str:
        """Set an actuator, or give it back with "auto". Returns its path.

        A ValueError says in words why it cannot be done.
        """
        path = find(name)
        if path is None:
            raise ValueError(f"VSS has no signal called {name}")
        leaf = catalogue()[path]
        if leaf.kind != "actuator":
            raise ValueError(f"{path} is no actuator but: {leaf.kind}")
        if path in self.missing:
            raise ValueError(f"this car has no {path}")
        with self._lock:
            if str(value).strip().lower() == AUTO:
                self._release(path)
                return path
            self._hold(path, leaf.parse(value))
            self._linked(path, release=False)
        return path

    def _hold(self, path: str, value) -> None:
        self._own.setdefault(path, self.get(path))
        self.orders[path] = value
        node, name = self._place[path]
        node[name] = self._changed[path] = value

    def _release(self, path: str) -> None:
        if path in self.orders:
            del self.orders[path]
            self._put(path.removeprefix("Vehicle."), self._own.pop(path))
            self._linked(path, release=True)

    def _linked(self, path: str, release: bool) -> None:
        """A door, window or lid has a switch, a position and is open or not: they go together."""
        thing, _, name = path.rpartition(".")
        if name not in ("IsOpen", "Position", "Switch") or f"{thing}.Position" not in self._place:
            return
        others = [f"{thing}.{other}" for other in ("IsOpen", "Position", "Switch")
                  if other != name and f"{thing}.{other}" in self._place]  # fmt: skip
        if release:
            for other in others:
                if other in self.orders:
                    del self.orders[other]
                    self._put(other.removeprefix("Vehicle."), self._own.pop(other))
            return
        value = self.get(path)
        if name == "Switch":
            opens = {"OPEN": 100, "ONE_SHOT_OPEN": 100, "CLOSE": 0, "ONE_SHOT_CLOSE": 0,
                     "TILT_UP": -100, "TILT_DOWN": 0}  # fmt: skip
            if value not in opens:
                return
            position = opens[value]
        else:
            position = value if name == "Position" else 100 * value
        for other in others:
            if other.endswith("Position"):
                self._hold(other, position)
            elif other.endswith("IsOpen"):
                self._hold(other, position != 0)
            else:
                self._hold(other, "INACTIVE")

    # The drive

    def advance(self, batch: Batch, start_us: int, around: dict[str, float | None]) -> None:
        """Up to the end of a batch that has a GPS fix. ``around``: see :func:`gaps`."""
        with self._lock:
            self._advance(batch, start_us, around)

    def _advance(self, batch: Batch, start_us: int, around: dict[str, float | None]) -> None:
        put, now, imu, fix = self._put, batch.signals[-1], batch.imu[-1], batch.gps[-1]
        dt = now.time_s - self._time_s if self._time_s is not None else 0.0
        self._time_s = now.time_s
        speed = now.speed_kmh / 3.6
        self._driven_m += speed * dt
        self._driven_s += dt
        moving = now.speed_kmh > 0.5
        self._stopped_s = 0.0 if moving else self._stopped_s + dt
        parked = self._stopped_s > PARKED_AFTER_S
        self._warm += (1 - self._warm) * (1 - math.exp(-dt / 300))
        time_us = start_us + round(now.time_s * 1_000_000)

        put("Speed", now.speed_kmh)
        put("IsMoving", moving)
        put("AverageSpeed", 3.6 * self._driven_m / self._driven_s if self._driven_s else 0.0)
        put("TraveledDistance", self._odometer_m + self._driven_m)
        put("TraveledDistanceSinceStart", self._driven_m)
        put("TripMeterReading", self._driven_m)
        put("TripDuration", self._driven_s)
        put("StartTime", _iso(start_us))
        put("Acceleration.Longitudinal", imu.accel_x_mps2)
        put("Acceleration.Lateral", imu.accel_y_mps2)
        put("Acceleration.Vertical", imu.accel_z_mps2 - GRAVITY)
        put("AngularVelocity.Roll", imu.gyro_x_dps)
        put("AngularVelocity.Pitch", imu.gyro_y_dps)
        put("AngularVelocity.Yaw", imu.gyro_z_dps)
        put("Orientation.Yaw", now.heading_deg)
        put("CurrentLocation.Latitude", fix.latitude)
        put("CurrentLocation.Longitude", fix.longitude)
        put("CurrentLocation.Altitude", fix.altitude_m)
        put("CurrentLocation.Heading", fix.course_deg)
        put("CurrentLocation.HorizontalAccuracy", fix.accuracy_m)
        put("CurrentLocation.VerticalAccuracy", 2 * fix.accuracy_m)
        put("CurrentLocation.Timestamp", _iso(time_us))
        service_m = 30_000_000 - (self._odometer_m + self._driven_m) % 30_000_000
        put("Service.DistanceToService", service_m / 1000)
        put("Service.IsServiceDue", service_m < 1_000_000)
        put("Service.TimeToService", service_m / 1000 * 2880)  # at 30 km a day

        self._steer(now, speed)
        force = CAR.mass_kg * (now.accel_mps2 + CAR.rolling_resistance * GRAVITY * moving)
        force += 0.5 * AIR_DENSITY * CAR.drag_area_m2 * speed**2
        if not moving:
            force = 0.0
        electric = 0.0 if self.petrol else max(min(force, 0.0), -REGEN_W / max(speed, 1.0))
        friction = min(force, 0.0) - electric if now.brake_kpa > 0 else 0.0
        self._brake(now, moving, parked, friction, electric)
        self._wheels(now, speed, force, moving)
        if self.petrol:
            self._engine(now, speed, max(force, 0.0), parked, dt)
        else:
            self._motors(speed, force if force > 0 else electric, parked, dt)
        self._lights(now)
        self._cabin(time_us)
        self._see(around, speed)

    def go_to(self, latitude: float, longitude: float) -> None:
        with self._lock:
            self._put("Cabin.Infotainment.Navigation.DestinationSet.Latitude", latitude)
            self._put("Cabin.Infotainment.Navigation.DestinationSet.Longitude", longitude)

    def _steer(self, now, speed: float) -> None:
        put = self._put
        wheel, road = -now.steering_deg, -now.steering_deg / CAR.steering_ratio  # VSS: left is +
        lateral = -speed * math.radians(now.yaw_rate_dps)
        put("Chassis.SteeringWheel.Angle", wheel)
        put("Chassis.Axle.Row1.SteeringAngle", road)
        put("MotionManagement.Steering.SteeringWheel.Angle", wheel)
        put("MotionManagement.Steering.SteeringWheel.Torque", lateral * 1.2)
        put("MotionManagement.Steering.Axle.Row1.SteerAngle", road)
        put("MotionManagement.Steering.Axle.Row1.RackPosition", road * 2.2)
        roll = CAR.mass_kg * lateral * 0.5
        put("MotionManagement.Suspension.Axle.*.RollTorque", roll / 2)

    def _brake(self, now, moving, parked, friction: float, electric: float) -> None:
        put, pedal = self._put, now.brake_kpa / 80  # 8 MPa is all the way down
        put("Chassis.Accelerator.PedalPosition", now.accelerator_percent)
        put("Chassis.Brake.PedalPosition", pedal)
        hard = moving and now.accel_mps2 < -6
        put("Chassis.Brake.IsDriverEmergencyBrakingDetected", hard)
        put("ADAS.EBA.IsEngaged", hard)
        put("Body.Lights.Brake.IsActive", "ACTIVE" if now.brake_kpa > 0 else "INACTIVE")
        put("Chassis.ParkingBrake.IsEngaged", parked)
        for row, share in (("Row1", 0.6), ("Row2", 0.4)):
            torque = friction * WHEEL_M * share / 2
            put(f"MotionManagement.Brake.Axle.{row}.Wheel.*.Torque", torque)
            put(f"MotionManagement.Brake.Axle.{row}.Wheel.*.TorqueArbitrated", torque)
        if not self.petrol:
            put("MotionManagement.Brake.VehicleForceElectricMinimumArbitrated", electric)

    def _wheels(self, now, speed: float, force: float, moving: bool) -> None:
        put, wheel = self._put, "Chassis.Axle.*.Wheel.*"
        # The outer wheels go faster in a bend. The yaw rate is positive to the right here.
        extra = math.radians(now.yaw_rate_dps) * 0.79 if moving else 0.0
        for side, there in (("Left", speed + extra), ("Right", speed - extra)):
            put(f"Chassis.Axle.*.Wheel.{side}.Speed", there * 3.6)
            put(f"Chassis.Axle.*.Wheel.{side}.AngularSpeed", math.degrees(there / WHEEL_M))
        if force > 0:
            front = 1.0 if self.petrol else FRONT
        else:
            front = 0.6
        for row, share in (("Row1", front), ("Row2", 1 - front)):
            put(f"Chassis.Axle.{row}.Torque", force * WHEEL_M * share)
            put(f"Chassis.Axle.{row}.Wheel.*.Torque", force * WHEEL_M * share / 2)
        warmth = 14 * self._warm
        put(f"{wheel}.Tire.AirTemperature", AIR_C + warmth)
        put(f"{wheel}.Tire.Temperature", AIR_C + warmth)
        put(f"{wheel}.Tire.RubberTemperature", AIR_C + 1.4 * warmth)
        for path, cold in zip(matching(f"{wheel}.Tire.Pressure"), self._tires, strict=True):
            put(path.removeprefix("Vehicle."), cold * (1 + warmth / 291))

    def _heating_w(self) -> float:
        """Air conditioning and electronics."""
        wanted = self.get("Vehicle.Cabin.HVAC.Station.Row1.Driver.Temperature")
        climate = 250 + 90 * abs(wanted - AIR_C)
        return 400 + climate * self.get("Vehicle.Cabin.HVAC.IsAirConditioningActive")

    def _motors(self, speed: float, force: float, parked: bool, dt: float) -> None:
        put, mechanical = self._put, force * speed
        loss = 0.08 * abs(mechanical)
        power = mechanical + loss + self._heating_w()  # out of the battery
        rpm = speed / WHEEL_M * 60 / (2 * math.pi) * MOTOR_GEAR
        for motor, row, share in (("Front", "Row1", FRONT), ("Rear", "Row2", 1 - FRONT)):
            torque = force * WHEEL_M / MOTOR_GEAR * share
            name = f"Powertrain.ElectricMotor.{motor}"
            put(f"{name}.Speed", rpm)
            put(f"{name}.Torque", torque)
            put(f"{name}.Power", mechanical * share / 1000)
            put(f"{name}.Temperature", AIR_C + 40 * self._warm)
            put(f"{name}.EngineCoolant.Temperature", AIR_C + 25 * self._warm)
            put(f"{name}.TimeInUse", self._odometer_m / 1000 / 35 + self._driven_s / 3600)
            put(f"MotionManagement.ElectricAxle.{row}.RotationalSpeed", rpm)
            put(f"MotionManagement.ElectricAxle.{row}.Torque", torque)
        self._gears(1, parked)
        kwh = power * dt / 3_600_000
        self._soc = min(100.0, max(0.0, self._soc - 100 * kwh / NET_KWH))
        self._kwh_used += max(kwh, 0.0)
        self._kwh_back += max(-kwh, 0.0)
        volts = 325 + 0.7 * self._soc - power * 0.0001
        battery, cell = "Powertrain.TractionBattery", volts / CELLS
        cells = [round(cell + offset, 4) for offset in self._cells]
        heat = AIR_C + 10 * self._warm
        before = self._odometer_m / 1000 * KWH_PER_KM
        reach = self._soc / 100 * NET_KWH / KWH_PER_KM * 1000
        put("Powertrain.AccumulatedBrakingEnergy", before * 0.2 + self._kwh_back)
        put("Powertrain.Range", reach)
        put("Powertrain.TimeRemaining", reach / 9)
        put(f"{battery}.Range", reach)
        put(f"{battery}.TimeRemaining", reach / 9)
        put(f"{battery}.CurrentPower", -power)  # VSS: into the battery is positive
        put(f"{battery}.CurrentCurrent", -power / volts)
        put(f"{battery}.CurrentVoltage", volts)
        put(f"{battery}.PowerLoss", loss / 4)
        put(f"{battery}.StateOfCharge.Current", self._soc)
        put(f"{battery}.StateOfCharge.Displayed", round(self._soc))
        put(f"{battery}.StateOfCharge.CurrentEnergy", self._soc / 100 * NET_KWH)
        put(f"{battery}.CellVoltage.CellVoltages", cells)
        put(f"{battery}.CellVoltage.Max", max(cells))
        put(f"{battery}.CellVoltage.Min", min(cells))
        put(f"{battery}.CellVoltage.IdMax", cells.index(max(cells)) + 1)
        put(f"{battery}.CellVoltage.IdMin", cells.index(min(cells)) + 1)
        put(f"{battery}.Temperature.Average", heat)
        put(f"{battery}.Temperature.Max", heat + 1.5)
        put(f"{battery}.Temperature.Min", heat - 1.5)
        put(f"{battery}.Temperature.CellTemperature",
            [round(heat + 500 * offset, 1) for offset in self._cells[:12]])  # fmt: skip
        used, charged = before + self._kwh_used, before + self._kwh_back
        put(f"{battery}.AccumulatedConsumedEnergy", used)
        put(f"{battery}.AccumulatedConsumedThroughput", used * 1000 / 350)
        put(f"{battery}.AccumulatedChargedEnergy", charged)
        put(f"{battery}.AccumulatedChargedThroughput", charged * 1000 / 350)

    def _engine(self, now, speed: float, force: float, parked: bool, dt: float) -> None:
        put, kmh = self._put, now.speed_kmh
        while self._gear < len(GEARS) and kmh > SHIFT_KMH[self._gear - 1]:
            self._gear += 1
        while self._gear > 1 and kmh < SHIFT_KMH[self._gear - 2] - 5:
            self._gear -= 1
        ratio = GEARS[self._gear - 1] * FINAL
        rpm = max(IDLE_RPM, speed / WHEEL_M * 60 / (2 * math.pi) * ratio)
        torque = force * WHEEL_M / ratio / 0.9
        power_kw = torque * rpm * 2 * math.pi / 60 / 1000
        coasting = force == 0 and kmh > 20  # the injection is cut
        grams = 0.0 if coasting else 0.2 + 0.07 * power_kw  # a second
        litres = grams / 745 * dt
        self._litres += litres
        self._fuel_l = max(0.0, self._fuel_l - litres)
        load = min(100.0, 100 * torque / 300)
        engine, fuel = "Powertrain.CombustionEngine", "Powertrain.FuelSystem"
        put(f"{engine}.Speed", rpm)
        put(f"{engine}.Torque", torque)
        put(f"{engine}.Power", power_kw)
        put(f"{engine}.TPS", max(3.0, now.accelerator_percent))
        put(f"{engine}.MAF", grams * 14.7)
        put(f"{engine}.MAP", 32 + 1.2 * load)
        put(f"{engine}.EOP", 150 + rpm / 15)
        put(f"{engine}.EngineCoolant.Temperature", AIR_C + 72 * self._warm)
        put(f"{engine}.EngineOil.Temperature", AIR_C + 77 * self._warm)
        put(f"{engine}.EngineHours", self._odometer_m / 1000 / 35 + self._driven_s / 3600)
        if not speed:
            self._idle_s += dt
        put(f"{engine}.IdleHours", self._odometer_m / 1000 / 160 + self._idle_s / 3600)
        self._gears(self._gear, parked)
        put("Powertrain.Transmission.ClutchEngagement", 100.0 if now.speed_kmh > 5 else 0.0)
        put("Powertrain.Transmission.ClutchWear", 15)
        km = self._driven_m / 1000
        average = 100 * self._litres / km if km > 0.2 else L_PER_100KM
        instant = grams / 745 * 3600 / kmh * 100 if kmh > 3 else 0.0
        reach = self._fuel_l / L_PER_100KM * 100_000
        put(f"{fuel}.AbsoluteLevel", self._fuel_l)
        put(f"{fuel}.RelativeLevel", 100 * self._fuel_l / TANK_L)
        put(f"{fuel}.IsFuelLevelLow", self._fuel_l < 7)
        put(f"{fuel}.IsFuelLevelEmpty", self._fuel_l == 0)
        put(f"{fuel}.AverageConsumption", average)
        put(f"{fuel}.InstantConsumption", instant)
        put(f"{fuel}.Instant*FuelEconomy", 100 / instant if instant else 0.0)
        put(f"{fuel}.DriveFuelEconomy", 100 / average)
        put(f"{fuel}.AfterRefuelingFuelEconomy", 100 / L_PER_100KM)
        put(f"{fuel}.CumulativeFuelEconomy", 100 / L_PER_100KM)
        put(f"{fuel}.ConsumptionSinceStart", self._litres)
        put(f"{fuel}.ConsumptionSinceLastRefuel", 48 - self._fuel_l)
        put(f"{fuel}.Range", reach)
        put(f"{fuel}.TimeRemaining", reach / 9)
        put("Powertrain.Range", reach)
        put("Powertrain.TimeRemaining", reach / 9)

    def _gears(self, gear: int, parked: bool) -> None:
        put, gearbox = self._put, "Powertrain.Transmission"
        put(f"{gearbox}.CurrentGear", 0 if parked else gear)
        put(f"{gearbox}.SelectedGear", 126 if parked else 127)
        put(f"{gearbox}.IsParkLockEngaged", parked)
        put(f"{gearbox}.Temperature", AIR_C + 45 * self._warm)
        put(f"{gearbox}.TravelledDistance", (self._odometer_m + self._driven_m) / 1000)

    def _lights(self, now) -> None:
        put, lights = self._put, "Body.Lights"
        hazard = self.get("Vehicle.Body.Lights.Hazard.IsSignaling")
        put(f"{lights}.DirectionIndicator.Left.IsSignaling", now.turn_left or hazard)
        put(f"{lights}.DirectionIndicator.Right.IsSignaling", now.turn_right or hazard)
        switch = self.get("Vehicle.Body.Lights.LightSwitch")
        beam = switch == "BEAM"
        put(f"{lights}.Beam.Low.IsOn", beam)
        put(f"{lights}.Beam.High.IsOn",
            beam and self.get("Vehicle.Body.Lights.IsHighBeamSwitchOn"))  # fmt: skip
        put(f"{lights}.Running.IsOn", switch in ("AUTO", "DAYTIME_RUNNING_LIGHTS"))
        put(f"{lights}.Parking.IsOn", switch == "POSITION")
        put(f"{lights}.LicensePlate.IsOn", beam or switch == "POSITION")
        cycles = {"SLOW": 30, "MEDIUM": 45, "FAST": 60, "INTERVAL": 10}
        for glass in ("Front", "Rear"):
            wiping = f"Body.Windshield.{glass}.Wiping"
            each = cycles.get(self.get(f"Vehicle.{wiping}.Mode"), 0)  # the rain sensor sees none
            turn = (now.time_s * each / 60) % 1
            put(f"{wiping}.System.IsWiping", each > 0)
            put(f"{wiping}.System.Mode", "WIPE" if each else "STOP_HOLD")
            put(f"{wiping}.System.Frequency", each)
            put(f"{wiping}.System.DriveCurrent", 4.0 if each else 0.0)
            put(f"{wiping}.System.ActualPosition", 110 * (1 - abs(2 * turn - 1)))
            put(f"{wiping}.System.IsPositionReached", not each)

    def _cabin(self, time_us: int) -> None:
        put, wander = self._put, self._random.gauss
        wanted = self.get("Vehicle.Cabin.HVAC.Station.Row1.Driver.Temperature")
        put("Cabin.HVAC.AmbientAirTemperature", AIR_C + 6 + (wanted - AIR_C - 6) * self._warm)
        put("LowVoltageBattery.CurrentVoltage", 14.1 + wander(0, 0.02))
        put("LowVoltageBattery.CurrentCurrent", 2.0 + wander(0, 0.2))
        self._pulse += (72 - self._pulse) * 0.002 + wander(0, 0.15)
        put("Driver.HeartRate", self._pulse)
        for unit in UNITS:
            self._load[unit] += (38 - self._load[unit]) * 0.01 + wander(0, 0.6)
            health, load = f"ControlUnit.{unit}.Health.Resources", self._load[unit]
            put(f"{health}.Utilization.CPU", load)
            put(f"{health}.Utilization.Memory", 40 + load / 4)
            put(f"{health}.Power", 6 + load / 10)
            put(f"{health}.Temperature", AIR_C + 22 * self._warm + load / 5)

    def _see(self, around: dict[str, float | None], speed: float) -> None:
        for where, gap in around.items():
            name = f"ADAS.ObstacleDetection.{where}"
            seconds = gap / speed if gap is not None and speed > 1 else None
            near = seconds is not None and seconds < 0.6 and where == "Front.Center"
            self._put(f"{name}.Distance", gap)
            self._put(f"{name}.TimeGap", None if seconds is None else seconds * 1000)
            self._put(f"{name}.IsWarning", near)

    def take(self) -> dict[str, object]:
        """What has changed since the last time, by path."""
        with self._lock:
            changed, self._changed = self._changed, {}
        return changed

    def table(self) -> list[dict[str, str]]:
        """A row for each signal, for people to read."""
        return [
            {
                "signal": path,
                "value": "not available" if (value := self.get(path)) is None else str(value),
                "unit": leaf.unit,
                "kind": leaf.kind,
                "set_by": "you" if path in self.orders else "car",
            }
            for path, leaf in catalogue().items()
        ]


PLACES = tuple(f"{end}.{side}" for end in ("Front", "Rear") for side in ("Left", "Center", "Right"))
SEEN_M, LONG_M = 80.0, 4.7


def gaps(here, others) -> dict[str, float | None]:
    """How far the nearest car is in each direction, in metres from bumper to bumper.

    Cars are (x, y, yaw) with yaw in radians, 0 = east. Directions without a car give None.
    """
    nearest: dict[str, float | None] = dict.fromkeys(PLACES)
    x, y, yaw = here
    cos, sin = math.cos(yaw), math.sin(yaw)
    for there_x, there_y, _ in others:
        dx, dy = there_x - x, there_y - y
        if abs(dx) > SEEN_M or abs(dy) > SEEN_M:
            continue
        ahead, left = dx * cos + dy * sin, dy * cos - dx * sin
        if abs(left) > 5 or abs(ahead) > SEEN_M:
            continue
        side = "Center" if abs(left) < 1.4 else "Left" if left > 0 else "Right"
        where = f"{'Front' if ahead > 0 else 'Rear'}.{side}"
        gap = max(0.0, abs(ahead) - LONG_M)
        if nearest[where] is None or gap < nearest[where]:
            nearest[where] = gap
    return nearest


class VssFleet:
    """The signals of every car: ten times a second for the ones someone looks at, else once."""

    def __init__(self, names: list[str], seed: int, origin: LocalOrigin):
        self.trips: dict[str, list[Trip]] = {}  # on a real place: where they are going
        self.cars = {name: VssCar(number, seed) for number, name in enumerate(names, 1)}
        self._origin = origin
        self._turn = 0

    def advance(self, batches: dict[str, Batch], start_us: int, wanted: set[str]) -> list[str]:
        """One step of the GPS. Returns the cars that have new values."""
        places = {}
        for name, batch in batches.items():
            now = batch.signals[-1]
            x, y = self._origin.to_local(now.latitude, now.longitude)
            places[name] = (x, y, math.radians(90 - now.heading_deg))
        done = []
        for number, (name, car) in enumerate(self.cars.items()):
            if name in wanted or (number + self._turn) % 10 == 0 or self._turn == 0:
                trips = self.trips.get(name, ())
                if batches[name].trip < len(trips):
                    car.go_to(*self._origin.to_geo(*trips[batches[name].trip].path[-1]))
                others = (place for other, place in places.items() if other != name)
                car.advance(batches[name], start_us, gaps(places[name], others))
                done.append(name)
        self._turn += 1
        return done
