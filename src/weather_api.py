import os
import requests


def _fetch_open_meteo(city: str) -> dict:
    """Free, instant live weather fallback requiring no API key."""
    try:
        geo_resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city.strip(), "count": 1, "language": "en", "format": "json"},
            timeout=6,
        )
        geo_data = geo_resp.json()
        results = geo_data.get("results")
        if not results:
            return {"success": False, "error": f"City '{city}' not found."}

        loc = results[0]
        weather_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": loc["latitude"],
                "longitude": loc["longitude"],
                "current": "temperature_2m,relative_humidity_2m",
            },
            timeout=6,
        )
        current = weather_resp.json().get("current", {})
        resolved = f"{loc.get('name', city)}, {loc.get('country_code', '')}".strip(", ")
        return {
            "success": True,
            "temperature": round(float(current["temperature_2m"]), 2),
            "humidity": round(float(current["relative_humidity_2m"]), 2),
            "resolved_city": resolved,
        }
    except Exception:
        return {
            "success": False,
            "error": "Weather service unreachable. Manual entry remains available.",
        }


def fetch_live_weather(city: str, api_key: str = None) -> dict:
    if not city.strip():
        return {"success": False, "error": "Please enter a valid city name."}

    key = (api_key or os.getenv("OPENWEATHER_API_KEY", "")).strip()
    if not key:
        return _fetch_open_meteo(city)

    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {"q": city.strip(), "appid": key, "units": "metric"}

    try:
        resp = requests.get(url, params=params, timeout=6)
        data = resp.json()
        if resp.status_code != 200:
            # Automatically fall back to Open-Meteo if key is still activating (401)
            fallback = _fetch_open_meteo(city)
            if fallback["success"]:
                return fallback
            return {
                "success": False,
                "error": data.get("message", "City not found or API error.").capitalize(),
            }
        return {
            "success": True,
            "temperature": round(float(data["main"]["temp"]), 2),
            "humidity": round(float(data["main"]["humidity"]), 2),
            "resolved_city": f"{data.get('name', city)}, {data.get('sys', {}).get('country', '')}".strip(", "),
        }
    except requests.RequestException:
        return _fetch_open_meteo(city)