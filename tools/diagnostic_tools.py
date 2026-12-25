def check_vpn_status() -> dict[str, object]:
    """Return a labeled simulation; this function never checks a real device."""
    return {
        "ok": True,
        "simulated": True,
        "check": "vpn_status",
        "status": "not_checked",
        "message": "Simulated diagnostic only. No device or network was queried.",
    }


def check_service_status(service_name: str) -> dict[str, object]:
    if not isinstance(service_name, str) or not service_name.strip():
        return {
            "ok": False,
            "simulated": True,
            "error": "service_name is required.",
        }
    normalized_name = service_name.strip()
    if len(normalized_name) > 80:
        return {
            "ok": False,
            "simulated": True,
            "error": "service_name must be 80 characters or fewer.",
        }
    return {
        "ok": True,
        "simulated": True,
        "check": "service_status",
        "service_name": normalized_name,
        "status": "not_checked",
        "message": "Simulated diagnostic only. No actual service was queried.",
    }
