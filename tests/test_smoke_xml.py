"""Local sanity check for Paper 05 MJCF XML generator (no GPU needed)."""
import xml.etree.ElementTree as ET
from src.tdcr_smoke_model import build_tdcr_mjcf


def test_tdcr_xml_well_formed() -> None:
    for use_spools in (False, True):
        xml = build_tdcr_mjcf(n_disks=10, use_spools=use_spools, with_contact_wall=True)
        root = ET.fromstring(xml)
        assert root.tag == "mujoco"
        tendons = root.findall("./tendon/spatial")
        assert len(tendons) == 4
        actuators = root.findall("./actuator/motor")
        assert len(actuators) == 4
    print("LOCAL XML TEST PASS (standard + spool TDCR well-formed)")


if __name__ == "__main__":
    test_tdcr_xml_well_formed()
