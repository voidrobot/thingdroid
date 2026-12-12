"""XC330-T288-T BAM actuator registration and mjlab wrapper."""

from thingdroid_rl.actuator.xc330_bam import (
    XC330_IN_SITU_JSON,
    XC330_PROVISIONAL_JSON,
    XC330BamActuator,
    XC330BamActuatorCfg,
    XC330T288Actuator,
    register_xc330_actuator,
)

__all__ = [
    "XC330BamActuator",
    "XC330BamActuatorCfg",
    "XC330T288Actuator",
    "XC330_IN_SITU_JSON",
    "XC330_PROVISIONAL_JSON",
    "register_xc330_actuator",
]
