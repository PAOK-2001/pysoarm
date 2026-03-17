import pytest

from pysoarm.driver import SOArmDriver


def pytest_addoption(parser):
    parser.addoption("--port", required=True, help="Serial port for the arm (e.g. /dev/ttyUSB0)")
    parser.addoption("--calib-file", required=True, help="Path to calibration JSON file")
    parser.addoption("--urdf-path", default=None, help="Path to URDF for kinematics; EE tests skipped if not provided")


@pytest.fixture(scope="module")
def joint_driver(request):
    port = request.config.getoption("--port")
    calib_file = request.config.getoption("--calib-file")

    d = SOArmDriver(port, calibration_file=calib_file)
    d.connect()
    d.home(speed=500)
    yield d
    d.disconnect()


@pytest.fixture(scope="module")
def ee_driver(request):
    urdf_path = request.config.getoption("--urdf-path")
    if urdf_path is None:
        pytest.skip("--urdf-path not provided; skipping EE tests")

    port = request.config.getoption("--port")
    calib_file = request.config.getoption("--calib-file")

    d = SOArmDriver(port, calibration_file=calib_file, urdf_path=urdf_path)
    d.connect()
    d.home(speed=500)
    yield d
    d.disconnect()
