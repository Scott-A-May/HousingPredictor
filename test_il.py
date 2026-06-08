import requests
import time

url = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/tigerWMS_ACS2024/MapServer/8/query"

all_features = []
offset = 0
batch_size = 1000

while True:
    params = {
        "where": "STATE='17'",
        "outFields": "GEOID,STATE,COUNTY,TRACT",
        "outSR": "4326",
        "f": "geojson",
        "returnGeometry": "true",
        "resultOffset": offset,
        "resultRecordCount": batch_size,
    }
    r = requests.get(url, params=params, timeout=60)
    gj = r.json()
    features = gj.get("features", [])
    all_features.extend(features)
    print(f"  Offset {offset}: got {len(features)} features (total so far: {len(all_features)})")
    
    if len(features) < batch_size:
        break
    offset += batch_size
    time.sleep(1)

print(f"\nTotal IL features: {len(all_features)}")