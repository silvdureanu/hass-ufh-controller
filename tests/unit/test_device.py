"""Test device helpers."""

from typing import Any

from custom_components.ufh_controller.device import device_info_kwargs


class _NewStyleInfo:
    """Stands in for DeviceInfo from Home Assistant 2026.12 onwards."""

    def __init__(self, **fields: Any) -> None:
        self._fields = fields

    def as_dict(self) -> dict[str, Any]:
        return dict(self._fields)


class TestDeviceInfoKwargs:
    """Test cases for device_info_kwargs."""

    def test_uses_as_dict_when_available(self) -> None:
        """New-style device info is converted with as_dict()."""
        info = _NewStyleInfo(name="Controller", manufacturer="UFH")
        assert device_info_kwargs(info) == {  # ty: ignore[invalid-argument-type]
            "name": "Controller",
            "manufacturer": "UFH",
        }

    def test_falls_back_to_mapping(self) -> None:
        """Old-style device info (a TypedDict) is copied as a mapping."""
        info = {"name": "Controller", "identifiers": {("ufh_controller", "x")}}
        result = device_info_kwargs(info)  # ty: ignore[invalid-argument-type]
        assert result == info
        assert result is not info
