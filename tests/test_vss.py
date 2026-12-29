import asyncio
import json

import pytest

from vehicle_sim import stream
from vehicle_sim.fleet import Vehicle
from vehicle_sim.geo import LocalOrigin
from vehicle_sim.state import VehicleState
from vehicle_sim.vss_car import VssFleet, gaps
from vehicle_sim.vss_catalogue import WHOLE, catalogue

HERE = LocalOrigin(48.149, 11.575)
NAMES = ["car-1", "car-2", "car-3"]  # the third has a petrol engine


def drive(seconds=20, speed=10.0, accel=0.0, turn=0.0):
    """Three cars side by side, heading north. Returns the fleet and the last batches."""
    fleet = VssFleet(NAMES, 1, HERE)
    cars = {name: Vehicle(name, 1, 515.0) for name in NAMES}
    for step in range(round(seconds * 20) + 1):
        t = step / 20
        now = speed + accel * t
        batches = {}
        for number, (name, car) in enumerate(cars.items()):
            place = HERE.to_geo(20.0 * number, speed * t)
            state = VehicleState(t, *place, (turn * t) % 360, now, accel)
            batches[name] = car.advance(state)
        if batches["car-1"].gps:
            fleet.advance(batches, 0, set(NAMES))
            last = batches
    return fleet, last


@pytest.fixture(scope="module")
def steady():
    return drive()[0]


def test_every_signal_has_a_value_that_the_catalogue_allows(steady):
    assert len(catalogue()) == 1382
    for car in steady.cars.values():
        for path, leaf in catalogue().items():
            value = car.get(path)
            if value is None:
                continue
            if leaf.datatype.endswith("[]"):
                assert isinstance(value, list), path
            elif leaf.datatype in ("boolean", "string"):
                assert type(value) is {"boolean": bool, "string": str}[leaf.datatype], path
                assert not leaf.allowed or value in leaf.allowed, path
            else:
                assert type(value) is int if leaf.datatype in WHOLE else type(value) in (int, float)
                assert leaf.low <= value <= leaf.high, path


def test_a_car_only_lacks_what_it_does_not_have(steady):
    electric, petrol = steady.cars["car-1"], steady.cars["car-3"]
    battery, engine = "Vehicle.Powertrain.TractionBattery.", "Vehicle.Powertrain.CombustionEngine."
    assert electric.get(battery + "CurrentVoltage") > 300 and petrol.get(battery + "Range") is None
    assert petrol.get(engine + "Speed") >= 800 and electric.get(engine + "Speed") is None


def test_the_signals_agree_with_the_drive(steady):
    electric, petrol = steady.cars["car-1"], steady.cars["car-3"]
    for car in (electric, petrol):
        assert car.get("Vehicle.Speed") == pytest.approx(36)
        assert car.get("Vehicle.Chassis.Axle.Row1.Wheel.Left.Speed") == pytest.approx(36, abs=0.1)
        assert car.get("Vehicle.TraveledDistanceSinceStart") == pytest.approx(200, abs=3)
        assert car.get("Vehicle.Powertrain.Transmission.SelectedGear") == 127
    assert electric.get("Vehicle.Powertrain.TractionBattery.CurrentPower") < 0  # out of it
    assert petrol.get("Vehicle.Powertrain.FuelSystem.ConsumptionSinceStart") > 0


def test_braking_charges_the_battery():
    car = drive(seconds=4, speed=15, accel=-2.0)[0].cars["car-1"]
    assert car.get("Vehicle.Powertrain.TractionBattery.CurrentPower") > 0
    assert car.get("Vehicle.Powertrain.ElectricMotor.Rear.Torque") < 0
    assert car.get("Vehicle.Body.Lights.Brake.IsActive") == "ACTIVE"


def test_left_is_positive_as_vss_says():
    car = drive(seconds=5, turn=-10.0)[0].cars["car-1"]
    assert car.get("Vehicle.Chassis.SteeringWheel.Angle") > 5
    assert car.get("Vehicle.AngularVelocity.Yaw") == pytest.approx(10, abs=1)
    wheel = "Vehicle.Chassis.Axle.Row1.Wheel."
    assert car.get(wheel + "Right.Speed") > car.get(wheel + "Left.Speed")  # the outer one


def test_setting_an_actuator_and_giving_it_back():
    fleet, batches = drive(seconds=1)
    car, door = fleet.cars["car-1"], "Vehicle.Cabin.Door.Row1.DriverSide."
    car.take()
    assert car.order("cabin.door.row1.driverside.isopen", "true") == door + "IsOpen"
    assert (car.get(door + "IsOpen"), car.get(door + "Position")) == (True, 100)
    assert car.take() == {
        door + "IsOpen": True,
        door + "Position": 100,
        door + "Switch": "INACTIVE",
    }
    car.order(door + "IsOpen", "auto")
    assert (car.get(door + "IsOpen"), car.get(door + "Position")) == (False, 0)
    assert not car.orders
    # One that the car itself moves: the order holds until it is given back.
    left = "Vehicle.Body.Lights.DirectionIndicator.Left.IsSignaling"
    car.order(left, True)
    fleet.advance(batches, 0, set(NAMES))
    assert car.get(left) is True
    car.order(left, "auto")
    assert car.get(left) is False
    # What follows from an order: the hazard lights are both indicators.
    car.order("Body.Lights.Hazard.IsSignaling", "on")
    fleet.advance(batches, 0, set(NAMES))
    assert car.get(left) is True
    assert fleet.cars["car-2"].get(left) is False


@pytest.mark.parametrize(
    ("name", "value", "why"),
    [
        ("Vehicle.Speed", "50", "sensor"),
        ("Vehicle.Length", "1", "attribute"),
        ("Vehicle.Nothing", "1", "no signal"),
        ("Vehicle.Powertrain.FuelSystem.IsFuelPortFlapOpen", "true", "has no"),
        ("Vehicle.Body.Horn.IsActive", "loud", "true or false"),
        ("Vehicle.Body.Trunk.Rear.Position", "101", "from 0 to 100"),
        ("Vehicle.Body.Trunk.Rear.Position", "nan", "from 0 to 100"),
        ("Vehicle.Body.Trunk.Rear.Position", "1.5", "whole"),
        ("Vehicle.Body.Lights.LightSwitch", "BRIGHT", "one of OFF"),
    ],
)
def test_a_wrong_order_is_refused_and_says_why(steady, name, value, why):
    with pytest.raises(ValueError, match=why):
        steady.cars["car-1"].order(name, value)
    assert not steady.cars["car-1"].orders


def test_gaps_to_the_cars_around():
    found = gaps((0, 0, 0.0), [(24.7, 0, 0), (50, 0, 0), (-14.7, 3, 0), (10, 30, 0)])
    assert found["Front.Center"] == pytest.approx(20)
    assert found["Rear.Left"] == pytest.approx(10)
    assert found["Front.Right"] is None


def test_the_stream_gives_all_of_them_and_then_the_changes():
    fleet, _ = drive(seconds=1)
    car = fleet.cars["car-1"]
    car.take()

    async def go():
        server = stream.StreamServer(frozenset(NAMES))
        await server.start("127.0.0.1", 0)
        reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
        writer.write(b"car-1 vss\n")
        while not server.wants_vss:
            await asyncio.sleep(0.01)
        assert server.wants_vss == {"car-1"}
        server.send({})  # the other kind of client gets nothing here
        server.send_vss("car-1", 1.0, car, car.take())
        car.order("Vehicle.Body.Horn.IsActive", True)
        server.send_vss("car-1", 1.1, car, car.take())
        reading = asyncio.create_task(reader.read())
        await server.stop()
        data = await reading
        writer.close()
        return [json.loads(line) for line in data.splitlines()]

    lines = asyncio.run(go())
    assert {line["path"] for line in lines[:1382]} == set(catalogue())
    assert [(line["path"], line["value"]) for line in lines[1382:-1]] == [
        ("Vehicle.Body.Horn.IsActive", True)
    ]
    assert lines[-1] == {"end": True, "lines": 1383}
